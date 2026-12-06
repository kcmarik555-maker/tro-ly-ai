package vn.trolyai.app

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * FaceFusion-style inverse warp and feathered alpha paste.
 * Compositing is restricted to the transformed face-mask ROI so 1080p/4K
 * frames do not allocate and scan several full-frame buffers per face.
 */
internal object AlphaFaceCompositor {
    private const val MASK_CENTER_X = 128.0
    private const val MASK_CENTER_Y = 132.0
    private const val MASK_RADIUS_X = 91.0
    private const val MASK_RADIUS_Y = 112.0
    // Signed-distance feather is symmetric around the ellipse boundary.
    private const val MASK_FEATHER_WIDTH = 24.0
    private const val ROI_PADDING = 2.0


    private fun findMaskBounds(mask: ByteArray): IntArray {
        var left = 256
        var top = 256
        var right = -1
        var bottom = -1
        for (y in 0 until 256) {
            for (x in 0 until 256) {
                if ((mask[y * 256 + x].toInt() and 0xff) == 0) continue
                if (x < left) left = x
                if (x > right) right = x
                if (y < top) top = y
                if (y > bottom) bottom = y
            }
        }
        require(right >= left && bottom >= top) { "Mặt nạ ghép không có vùng alpha hợp lệ." }
        return intArrayOf(left, top, right, bottom)
    }

    fun paste(
        targetBgr: Mat,
        swappedCropBgr: Mat,
        landmarks: List<FaceAlignment.Point>,
        temporalColorSmoother: FaceColorTemporalSmoother? = null,
        adaptiveMask: ByteArray? = null,
        /** FaceOcc logits already projected into the same AlphaFace 256x256 crop. */
        visibleFaceLogits: FloatArray? = null
    ) {
        require(!targetBgr.empty() && targetBgr.type() == CvType.CV_8UC3)
        require(!swappedCropBgr.empty() && swappedCropBgr.type() == CvType.CV_8UC3)
        require(swappedCropBgr.cols() == 256 && swappedCropBgr.rows() == 256)

        val transform = FaceAlignment.estimateSimilarityRobust(
            landmarks, FaceAlignment.arcFace128Template(256, 256)
        )
        val maskBytes = if (adaptiveMask != null) {
            require(adaptiveMask.size == 256 * 256) {
                "Mặt nạ Face Mesh phải có kích thước 256×256."
            }
            // FaceOcc logits are accepted only with a crop-aligned geometric
            // mask. Never apply segmentation logits to the legacy oval fallback.
            if (visibleFaceLogits != null) {
                FaceOccMaskRefiner.refineAlpha(adaptiveMask, visibleFaceLogits)
            } else {
                adaptiveMask
            }
        } else {
            require(visibleFaceLogits == null) {
                "FaceOcc cần mặt nạ Face Mesh đã căn chỉnh cùng crop."
            }
            FaceMaskAlpha.create(
                width = 256,
                height = 256,
                centerX = MASK_CENTER_X,
                centerY = MASK_CENTER_Y,
                radiusX = MASK_RADIUS_X,
                radiusY = MASK_RADIUS_Y,
                featherWidth = MASK_FEATHER_WIDTH
            )
        }
        val maskBounds = findMaskBounds(maskBytes)
        val cropToFrame = Mat(2, 3, CvType.CV_64F)
        val adjustedCropToRoi = Mat(2, 3, CvType.CV_64F)
        val cropMask = Mat.zeros(256, 256, CvType.CV_8UC1)
        val targetAlignedCrop = Mat()
        var frameFaceRoi: Mat? = null
        var frameMaskRoi: Mat? = null
        var targetRoi: Mat? = null
        try {
            // Invert the exact source-frame -> aligned-crop transform.
            val frameToCrop = Mat(2, 3, CvType.CV_64F)
            try {
                frameToCrop.put(0, 0, *doubleArrayOf(
                    transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                    transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
                ))
                Imgproc.invertAffineTransform(frameToCrop, cropToFrame)
                Imgproc.warpAffine(
                    targetBgr, targetAlignedCrop, frameToCrop, Size(256.0, 256.0),
                    Imgproc.INTER_LINEAR, org.opencv.core.Core.BORDER_REPLICATE
                )
            } finally {
                frameToCrop.release()
            }

            // The alpha-mask bounds include its feather transition and bound every
            // pixel that can contribute to the composite.
            val leftCrop = maskBounds[0].toDouble()
            val topCrop = maskBounds[1].toDouble()
            val rightCrop = maskBounds[2].toDouble()
            val bottomCrop = maskBounds[3].toDouble()
            val matrix = cropToFrame.get(0, 0)
                ?: error("Không đọc được ma trận biến đổi khuôn mặt.")
            val corners = arrayOf(
                leftCrop to topCrop,
                rightCrop to topCrop,
                rightCrop to bottomCrop,
                leftCrop to bottomCrop
            )
            var minX = Double.POSITIVE_INFINITY
            var minY = Double.POSITIVE_INFINITY
            var maxX = Double.NEGATIVE_INFINITY
            var maxY = Double.NEGATIVE_INFINITY
            for ((x, y) in corners) {
                val mappedX = matrix[0] * x + matrix[1] * y + matrix[2]
                val mappedY = matrix[3] * x + matrix[4] * y + matrix[5]
                minX = min(minX, mappedX)
                minY = min(minY, mappedY)
                maxX = max(maxX, mappedX)
                maxY = max(maxY, mappedY)
            }
            val left = floor(minX - ROI_PADDING).toInt().coerceIn(0, targetBgr.cols())
            val top = floor(minY - ROI_PADDING).toInt().coerceIn(0, targetBgr.rows())
            val right = ceil(maxX + ROI_PADDING).toInt().coerceIn(0, targetBgr.cols())
            val bottom = ceil(maxY + ROI_PADDING).toInt().coerceIn(0, targetBgr.rows())
            if (right <= left || bottom <= top) return

            val roi = Rect(left, top, right - left, bottom - top)
            val destinationRoi = targetBgr.submat(roi)
            targetRoi = destinationRoi

            // Convert crop -> full-frame coordinates into crop -> ROI coordinates.
            adjustedCropToRoi.put(0, 0, *doubleArrayOf(
                matrix[0], matrix[1], matrix[2] - left,
                matrix[3], matrix[4], matrix[5] - top
            ))
            val faceRoi = Mat()
            val maskRoi = Mat()
            frameFaceRoi = faceRoi
            frameMaskRoi = maskRoi

            // Match broad skin-tone/illumination statistics before inverse warping.
            // The matcher is deliberately conservative to avoid erasing source identity.
            FaceColorMatcher.matchInPlace(swappedCropBgr, targetAlignedCrop, temporalColorSmoother)
            Imgproc.warpAffine(
                swappedCropBgr, faceRoi, adjustedCropToRoi,
                Size(roi.width.toDouble(), roi.height.toDouble()),
                Imgproc.INTER_LINEAR, org.opencv.core.Core.BORDER_REPLICATE
            )

            // Smooth signed-distance feather avoids a hard oval seam. The
            // feather width is measured in crop pixels and remains consistent
            // across the ellipse's horizontal and vertical axes.
            check(cropMask.put(0, 0, maskBytes) == maskBytes.size) {
                "Không tạo đủ dữ liệu mặt nạ khuôn mặt."
            }
            Imgproc.warpAffine(
                cropMask, maskRoi, adjustedCropToRoi,
                Size(roi.width.toDouble(), roi.height.toDouble()),
                Imgproc.INTER_LINEAR, org.opencv.core.Core.BORDER_CONSTANT, Scalar(0.0)
            )

            val pixelCount = Math.multiplyExact(roi.width, roi.height)
            val target = ByteArray(Math.multiplyExact(pixelCount, 3))
            val face = ByteArray(target.size)
            val alpha = ByteArray(pixelCount)
            check(destinationRoi.get(0, 0, target) == target.size) {
                "Không đọc đủ vùng ảnh đích."
            }
            check(faceRoi.get(0, 0, face) == face.size) {
                "Không đọc đủ vùng ảnh đã hoán đổi."
            }
            check(maskRoi.get(0, 0, alpha) == alpha.size) {
                "Không đọc đủ mặt nạ ghép."
            }

            for (pixel in alpha.indices) {
                val a = alpha[pixel].toInt() and 0xff
                if (a == 0) continue
                val inverseA = 255 - a
                val offset = pixel * 3
                for (channel in 0..2) {
                    val original = target[offset + channel].toInt() and 0xff
                    val replacement = face[offset + channel].toInt() and 0xff
                    target[offset + channel] = (
                        (replacement * a + original * inverseA + 127) / 255
                    ).toByte()
                }
            }
            check(destinationRoi.put(0, 0, target) == target.size) {
                "Không ghi đủ vùng ảnh sau khi ghép khuôn mặt."
            }
        } finally {
            targetRoi?.release()
            frameFaceRoi?.release()
            frameMaskRoi?.release()
            cropToFrame.release()
            adjustedCropToRoi.release()
            cropMask.release()
            targetAlignedCrop.release()
        }
    }
}
