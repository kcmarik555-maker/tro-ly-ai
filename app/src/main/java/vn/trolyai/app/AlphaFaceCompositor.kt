package vn.trolyai.app

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * FaceFusion-style inverse warp and feathered alpha paste.
 * Avoids Poisson cloning, which can shift skin tones and create halos.
 */
internal object AlphaFaceCompositor {
    fun paste(
        targetBgr: Mat,
        swappedCropBgr: Mat,
        landmarks: List<FaceAlignment.Point>
    ) {
        require(!targetBgr.empty() && targetBgr.type() == CvType.CV_8UC3)
        require(!swappedCropBgr.empty() && swappedCropBgr.type() == CvType.CV_8UC3)
        require(swappedCropBgr.cols() == 256 && swappedCropBgr.rows() == 256)

        val transform = FaceAlignment.estimateSimilarity(
            landmarks, FaceAlignment.arcFace128Template(256, 256)
        )
        val cropToFrame = Mat(2, 3, CvType.CV_64F)
        val frameFace = Mat()
        val cropMask = Mat.zeros(256, 256, CvType.CV_8UC1)
        val frameMask = Mat()
        try {
            cropToFrame.put(0, 0, *doubleArrayOf(
                transform.m00.toDouble(), -transform.m01.toDouble(), 0.0,
                transform.m10.toDouble(), transform.m11.toDouble(), 0.0
            ))
            // Use the exact inverse of the source-frame -> aligned-crop matrix.
            val frameToCrop = Mat(2, 3, CvType.CV_64F)
            try {
                frameToCrop.put(0, 0, *doubleArrayOf(
                    transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                    transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
                ))
                Imgproc.invertAffineTransform(frameToCrop, cropToFrame)
            } finally {
                frameToCrop.release()
            }

            Imgproc.warpAffine(
                swappedCropBgr, frameFace, cropToFrame,
                Size(targetBgr.cols().toDouble(), targetBgr.rows().toDouble()),
                Imgproc.INTER_LINEAR, org.opencv.core.Core.BORDER_REPLICATE
            )

            // Face oval includes forehead, cheeks and chin; blur softens its edge.
            Imgproc.ellipse(
                cropMask, Point(128.0, 132.0), Size(91.0, 112.0),
                0.0, 0.0, 360.0, Scalar(255.0), -1
            )
            Imgproc.GaussianBlur(cropMask, cropMask, Size(0.0, 0.0), 9.0)
            Imgproc.warpAffine(
                cropMask, frameMask, cropToFrame,
                Size(targetBgr.cols().toDouble(), targetBgr.rows().toDouble()),
                Imgproc.INTER_LINEAR, org.opencv.core.Core.BORDER_CONSTANT, Scalar(0.0)
            )

            val target = ByteArray(Math.multiplyExact(
                Math.multiplyExact(targetBgr.rows(), targetBgr.cols()), 3
            ))
            val face = ByteArray(target.size)
            val alpha = ByteArray(targetBgr.rows() * targetBgr.cols())
            check(targetBgr.get(0, 0, target) == target.size) { "Không đọc đủ ảnh đích." }
            check(frameFace.get(0, 0, face) == face.size) { "Không đọc đủ ảnh đã hoán đổi." }
            check(frameMask.get(0, 0, alpha) == alpha.size) { "Không đọc đủ mặt nạ ghép." }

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
            check(targetBgr.put(0, 0, target) == target.size) {
                "Không ghi đủ ảnh sau khi ghép khuôn mặt."
            }
        } finally {
            cropToFrame.release()
            frameFace.release()
            cropMask.release()
            frameMask.release()
        }
    }
}
