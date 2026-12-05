package vn.trolyai.app

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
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
    // Gaussian sigma 9 has useful support of roughly three standard deviations.
    private const val MASK_BLUR_SUPPORT = 27.0
    private const val ROI_PADDING = 2.0

    fun paste(
        targetBgr: Mat,
        swappedCropBgr: Mat,
        landmarks: List<FaceAlignment.Point>,
        temporalColorSmoother: FaceColorTemporalSmoother? = null
    ) {
        require(!targetBgr.empty() && targetBgr.type() == CvType.CV_8UC3)
        require(!swappedCropBgr.empty() && swappedCropBgr.type() == CvType.CV_8UC3)
        require(swappedCropBgr.cols() == 256 && swappedCropBgr.rows() == 256)

        val transform = FaceAlignment.estimateSimilarityRobust(
            landmarks, FaceAlignment.arcFace128Template(256, 256)
        )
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

            // The feathered oval, including Gaussian support, bounds all pixels
            // that can contribute to the composite. Transform its four corners.
            val marginX = MASK_RADIUS_X + MASK_BLUR_SUPPORT
            val marginY = MASK_RADIUS_Y + MASK_BLUR_SUPPORT
            val leftCrop = MASK_CENTER_X - marginX
            val rightCrop = MASK_CENTER_X + marginX
            val topCrop = MASK_CENTER_Y - marginY
            val bottomCrop = MASK_CENTER_Y + marginY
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

            // Face oval includes forehead, cheeks and chin; blur softens its edge.
            Imgproc.ellipse(
                cropMask, Point(MASK_CENTER_X, MASK_CENTER_Y),
                Size(MASK_RADIUS_X, MASK_RADIUS_Y),
                0.0, 0.0, 360.0, Scalar(255.0), -1
            )
            Imgproc.GaussianBlur(cropMask, cropMask, Size(0.0, 0.0), 9.0)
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
