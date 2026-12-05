package vn.trolyai.app

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Conservative per-channel mean/std transfer in aligned face space.
 * Statistics are measured only inside an inset facial oval, excluding most
 * hair/background and the feathered boundary. The swapped crop is modified
 * in place to avoid another full 256x256 image allocation.
 */
internal object FaceColorMatcher {
    private const val CENTER_X = 128.0
    private const val CENTER_Y = 132.0
    private const val RADIUS_X = 76.0
    private const val RADIUS_Y = 96.0
    private const val STRENGTH = 0.65
    private const val MIN_STD = 2.0

    fun matchInPlace(\n        swappedBgr: Mat,\n        targetAlignedBgr: Mat,\n        temporalSmoother: FaceColorTemporalSmoother? = null\n    ) {
        require(!swappedBgr.empty() && swappedBgr.type() == CvType.CV_8UC3)
        require(!targetAlignedBgr.empty() && targetAlignedBgr.type() == CvType.CV_8UC3)
        require(swappedBgr.rows() == targetAlignedBgr.rows() &&
            swappedBgr.cols() == targetAlignedBgr.cols())

        val mask = Mat.zeros(swappedBgr.rows(), swappedBgr.cols(), CvType.CV_8UC1)
        val blendMask = Mat.zeros(swappedBgr.rows(), swappedBgr.cols(), CvType.CV_8UC1)
        val sourceMean = Mat()
        val sourceStd = Mat()
        val targetMean = Mat()
        val targetStd = Mat()
        try {
            Imgproc.ellipse(
                mask, Point(CENTER_X, CENTER_Y), Size(RADIUS_X, RADIUS_Y),
                0.0, 0.0, 360.0, Scalar(255.0), -1
            )
            Core.meanStdDev(swappedBgr, sourceMean, sourceStd, mask)
            Core.meanStdDev(targetAlignedBgr, targetMean, targetStd, mask)
            mask.copyTo(blendMask)
            Imgproc.GaussianBlur(blendMask, blendMask, Size(0.0, 0.0), 12.0)

            val source = ByteArray(swappedBgr.rows() * swappedBgr.cols() * 3)
            val maskBytes = ByteArray(swappedBgr.rows() * swappedBgr.cols())
            check(swappedBgr.get(0, 0, source) == source.size)
            check(blendMask.get(0, 0, maskBytes) == maskBytes.size)
            val measuredMeans = DoubleArray(3) { targetMean.get(0, it)[0] }
            val measuredStds = DoubleArray(3) { targetStd.get(0, it)[0] }
            val stableTarget = temporalSmoother?.update(measuredMeans, measuredStds)
            val means = stableTarget?.first ?: measuredMeans
            val targetStds = stableTarget?.second ?: measuredStds
            val sourceMeans = DoubleArray(3) { sourceMean.get(0, it)[0] }
            val sourceStds = DoubleArray(3) { sourceStd.get(0, it)[0] }

            for (pixel in 0 until swappedBgr.rows() * swappedBgr.cols()) {
                val feather = (maskBytes[pixel].toInt() and 0xff) / 255.0
                if (feather <= 0.0) continue
                val offset = pixel * 3
                for (channel in 0..2) {
                    val original = source[offset + channel].toInt() and 0xff
                    val corrected = FaceColorTransfer.apply(
                        original.toDouble(), sourceMeans[channel], sourceStds[channel],
                        means[channel], targetStds[channel], feather, STRENGTH
                    )
                    source[offset + channel] = corrected.toInt().coerceIn(0, 255).toByte()
                }
            }
            check(swappedBgr.put(0, 0, source) == source.size)
        } finally {
            mask.release()
            blendMask.release()
            sourceMean.release()
            sourceStd.release()
            targetMean.release()
            targetStd.release()
        }
    }
}
