package vn.trolyai.app

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.ceil
import kotlin.math.floor

/**
 * Pastes an AlphaFace aligned crop back into the target BGR frame.
 * Warping and blending are restricted to the transformed crop's ROI so large
 * target images do not require several additional full-frame Mats and arrays.
 * Blends in place and returns the same target Mat, retaining its dimensions without
 * allocating a second full-frame copy. The caller must treat the input as consumed.
 *
 * Uses a feathered box mask aligned to FaceFusion's default mask construction.
 * This is not semantic segmentation: occlusions and color mismatch still need
 * real-photo validation and may require dedicated models or color correction.
 */
internal object FaceCropCompositor {
    private fun clearMaskRegion(mask: Mat, rect: Rect) {
        val region = mask.submat(rect)
        try {
            region.setTo(Scalar(0.0))
        } finally {
            region.release()
        }
    }

    fun composite(
        targetFrameBgr: Mat,
        swappedCropBgr: Mat,
        targetLandmarks: List<FaceAlignment.Point>
    ): Mat {
        require(!targetFrameBgr.empty() && targetFrameBgr.type() == CvType.CV_8UC3) {
            "Khung hình đích phải là BGR 8-bit."
        }
        require(!swappedCropBgr.empty() && swappedCropBgr.rows() == 256 &&
            swappedCropBgr.cols() == 256 && swappedCropBgr.type() == CvType.CV_8UC3) {
            "Ảnh AlphaFace phải là crop BGR 256×256."
        }
        val transform = FaceAlignment.estimateSimilarity(
            targetLandmarks, FaceAlignment.arcFace128Template(256, 256)
        )
        val forward = Mat(2, 3, CvType.CV_64F)
        val inverse = Mat()
        val localInverse = Mat()
        val cropMask = Mat.zeros(256, 256, CvType.CV_8UC1)
        val warpedFace = Mat()
        val warpedMask = Mat()
        var targetRoi: Mat? = null
        try {
            forward.put(0, 0, *doubleArrayOf(
                transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
            ))
            Imgproc.invertAffineTransform(forward, inverse)

            // Match FaceFusion's default box-mask construction for a 256px crop:
            // keep a soft central region and feather the crop boundary. This is
            // not an occlusion mask; hands/hair crossing the face still need a
            // dedicated occluder model before they can be preserved reliably.
            val blurAmount = (256 * 0.5 * 0.3).toInt()
            val blurArea = (blurAmount / 2).coerceAtLeast(1)
            cropMask.create(256, 256, CvType.CV_32FC1)
            cropMask.setTo(Scalar(1.0))
            clearMaskRegion(cropMask, Rect(0, 0, 256, blurArea))
            clearMaskRegion(cropMask, Rect(0, 256 - blurArea, 256, blurArea))
            clearMaskRegion(cropMask, Rect(0, 0, blurArea, 256))
            clearMaskRegion(cropMask, Rect(256 - blurArea, 0, blurArea, 256))
            if (blurAmount > 0) {
                Imgproc.GaussianBlur(
                    cropMask, cropMask, Size(0.0, 0.0),
                    blurAmount * 0.25, blurAmount * 0.25
                )
            }

            // Map the aligned crop corners into the target frame to find the smallest
            // destination rectangle needed for both affine warps.
            val matrix = DoubleArray(6)
            require(inverse.get(0, 0, matrix) == matrix.size) {
                "Không đọc được phép biến đổi affine ngược."
            }
            val corners = arrayOf(
                0.0 to 0.0, 255.0 to 0.0,
                0.0 to 255.0, 255.0 to 255.0
            ).map { (x, y) ->
                (matrix[0] * x + matrix[1] * y + matrix[2]) to
                    (matrix[3] * x + matrix[4] * y + matrix[5])
            }
            val left = floor(corners.minOf { it.first }).toInt().coerceIn(0, targetFrameBgr.cols())
            val top = floor(corners.minOf { it.second }).toInt().coerceIn(0, targetFrameBgr.rows())
            val right = ceil(corners.maxOf { it.first }).toInt().plus(1)
                .coerceIn(0, targetFrameBgr.cols())
            val bottom = ceil(corners.maxOf { it.second }).toInt().plus(1)
                .coerceIn(0, targetFrameBgr.rows())
            require(right > left && bottom > top) {
                "Vùng khuôn mặt nằm ngoài ảnh đích; không thể ghép."
            }
            val roi = Rect(left, top, right - left, bottom - top)

            // The inverse matrix maps crop coordinates to full-frame coordinates.
            // Shift its destination origin so the same mapping targets this ROI.
            localInverse.create(2, 3, CvType.CV_64F)
            localInverse.put(0, 0, *doubleArrayOf(
                matrix[0], matrix[1], matrix[2] - left,
                matrix[3], matrix[4], matrix[5] - top
            ))
            val roiSize = Size(roi.width.toDouble(), roi.height.toDouble())
            Imgproc.warpAffine(
                swappedCropBgr, warpedFace, localInverse, roiSize,
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0)
            )
            Imgproc.warpAffine(
                cropMask, warpedMask, localInverse, roiSize,
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0)
            )

            targetRoi = targetFrameBgr.submat(roi)
            val pixelCount = Math.multiplyExact(roi.width, roi.height)
            val targetBytes = ByteArray(Math.multiplyExact(pixelCount, 3))
            val faceBytes = ByteArray(targetBytes.size)
            val maskValues = FloatArray(pixelCount)
            require(targetRoi.get(0, 0, targetBytes) == targetBytes.size)
            require(warpedFace.get(0, 0, faceBytes) == faceBytes.size)
            require(warpedMask.get(0, 0, maskValues) == maskValues.size)

            val blended = ByteArray(targetBytes.size)
            for (pixel in maskValues.indices) {
                val alpha = maskValues[pixel].coerceIn(0f, 1f)
                val offset = pixel * 3
                for (channel in 0..2) {
                    val original = targetBytes[offset + channel].toInt() and 0xff
                    val replacement = faceBytes[offset + channel].toInt() and 0xff
                    blended[offset + channel] =
                        (original * (1f - alpha) + replacement * alpha)
                            .toInt().coerceIn(0, 255).toByte()
                }
            }

            // Mutate only the face ROI; avoid another full-frame clone on memory-limited phones.
            require(targetRoi.put(0, 0, blended) == blended.size) {
                "Không ghi đủ dữ liệu vùng ảnh đã ghép."
            }
            return targetFrameBgr
        } catch (error: Throwable) {
            throw error
        } finally {
            targetRoi?.release()
            forward.release()
            inverse.release()
            localInverse.release()
            cropMask.release()
            warpedFace.release()
            warpedMask.release()
        }
    }
}
