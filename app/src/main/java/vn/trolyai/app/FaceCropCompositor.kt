package vn.trolyai.app

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Pastes an AlphaFace aligned crop back into the target BGR frame.
 * Uses the inverse five-point similarity transform and a feathered elliptical mask.
 * This is a conservative first compositor; real-photo edge/occlusion quality still
 * requires device validation and may need semantic masks/color matching.
 */
internal object FaceCropCompositor {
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
        val cropMask = Mat.zeros(256, 256, CvType.CV_8UC1)
        val fullMask = Mat()
        val warpedFace = Mat()
        val blurredMask = Mat()
        val output = Mat()
        try {
            forward.put(0, 0, *doubleArrayOf(
                transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
            ))
            Core.invertAffineTransform(forward, inverse)
            // Keep the blend inside the central facial oval; feather the edge to hide seams.
            Imgproc.ellipse(
                cropMask, Point(128.0, 130.0), Size(108.0, 116.0),
                0.0, 0.0, 360.0, Scalar(255.0), -1
            )
            Imgproc.GaussianBlur(cropMask, cropMask, Size(31.0, 31.0), 0.0)
            val frameSize = Size(targetFrameBgr.cols().toDouble(), targetFrameBgr.rows().toDouble())
            Imgproc.warpAffine(
                swappedCropBgr, warpedFace, inverse, frameSize,
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0)
            )
            Imgproc.warpAffine(
                cropMask, fullMask, inverse, frameSize,
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0)
            )
            val targetBytes = ByteArray(targetFrameBgr.rows() * targetFrameBgr.cols() * 3)
            val faceBytes = ByteArray(targetBytes.size)
            val maskBytes = ByteArray(targetFrameBgr.rows() * targetFrameBgr.cols())
            require(targetFrameBgr.get(0, 0, targetBytes) == targetBytes.size)
            require(warpedFace.get(0, 0, faceBytes) == faceBytes.size)
            require(fullMask.get(0, 0, maskBytes) == maskBytes.size)
            val blended = ByteArray(targetBytes.size)
            for (pixel in maskBytes.indices) {
                val alpha = (maskBytes[pixel].toInt() and 0xff) / 255f
                val offset = pixel * 3
                for (channel in 0..2) {
                    val original = targetBytes[offset + channel].toInt() and 0xff
                    val replacement = faceBytes[offset + channel].toInt() and 0xff
                    blended[offset + channel] =
                        (original * (1f - alpha) + replacement * alpha).toInt().coerceIn(0, 255).toByte()
                }
            }
            output.create(targetFrameBgr.rows(), targetFrameBgr.cols(), CvType.CV_8UC3)
            output.put(0, 0, blended)
            return output
        } catch (error: Throwable) {
            output.release()
            throw error
        } finally {
            forward.release()
            inverse.release()
            cropMask.release()
            fullMask.release()
            warpedFace.release()
            blurredMask.release()
        }
    }
}
