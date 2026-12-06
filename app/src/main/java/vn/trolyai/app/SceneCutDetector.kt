package vn.trolyai.app

import kotlin.math.abs

/**
 * Conservative cut detector over a small grayscale frame signature.
 *
 * It is intentionally fail-closed: a detected cut stops the export so tracks
 * selected in the previous shot cannot be assigned to faces in a new shot.
 * It does not attempt to identify or carry identities across scene boundaries.
 */
internal class SceneCutDetector(
    private val meanDifferenceThreshold: Float = 0.36f,
    private val histogramDistanceThreshold: Float = 0.32f,
    private val hardDifferenceThreshold: Float = 0.58f
) {
    private var previous: IntArray? = null

    init {
        require(meanDifferenceThreshold in 0f..1f)
        require(histogramDistanceThreshold in 0f..1f)
        require(hardDifferenceThreshold in 0f..1f)
        require(hardDifferenceThreshold >= meanDifferenceThreshold)
    }

    /**
     * Returns true when the new signature is sufficiently different to be
     * treated as a scene cut. Signatures contain 8-bit luma samples.
     */
    fun observe(lumaSamples: IntArray): Boolean {
        require(lumaSamples.isNotEmpty()) { "Scene signature cannot be empty." }
        require(lumaSamples.all { it in 0..255 }) { "Scene signature values must be 8-bit luma." }

        val old = previous
        if (old == null) {
            previous = lumaSamples.copyOf()
            return false
        }
        require(old.size == lumaSamples.size) { "Scene signature dimensions changed." }

        var absoluteDifference = 0L
        for (index in old.indices) {
            absoluteDifference += abs(old[index] - lumaSamples[index]).toLong()
        }
        val meanDifference = absoluteDifference.toFloat() / (old.size * 255f)
        val histogramDistance = chiSquareHistogramDistance(old, lumaSamples)
        val isCut = meanDifference >= hardDifferenceThreshold ||
            (meanDifference >= meanDifferenceThreshold &&
                histogramDistance >= histogramDistanceThreshold)

        // Do not replace the baseline on a cut: the caller is expected to stop
        // the export, not silently begin tracking a different scene.
        if (!isCut) previous = lumaSamples.copyOf()
        return isCut
    }

    fun reset() {
        previous = null
    }

    private fun chiSquareHistogramDistance(first: IntArray, second: IntArray): Float {
        val firstHistogram = IntArray(HISTOGRAM_BINS)
        val secondHistogram = IntArray(HISTOGRAM_BINS)
        first.forEach { firstHistogram[it * HISTOGRAM_BINS / 256]++ }
        second.forEach { secondHistogram[it * HISTOGRAM_BINS / 256]++ }

        var distance = 0.0
        for (bin in 0 until HISTOGRAM_BINS) {
            val a = firstHistogram[bin].toDouble() / first.size
            val b = secondHistogram[bin].toDouble() / second.size
            val sum = a + b
            if (sum > 0.0) {
                val delta = a - b
                distance += 0.5 * delta * delta / sum
            }
        }
        return distance.toFloat().coerceIn(0f, 1f)
    }

    private companion object {
        const val HISTOGRAM_BINS = 16
    }
}
