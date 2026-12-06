package vn.trolyai.app

/**
 * Conservative scene-cut detector over a sparse grayscale frame signature.
 *
 * Pixel-wise differences alone are deliberately not treated as a cut: camera
 * motion and moving subjects can rearrange sample values while the scene's
 * luminance distribution remains similar. A cut requires both a substantial
 * mean-luma change and a histogram change.
 */
internal class SceneCutDetector(
    private val meanDifferenceThreshold: Float = 0.36f,
    private val histogramDistanceThreshold: Float = 0.32f
) {
    private var previous: IntArray? = null

    init {
        require(meanDifferenceThreshold in 0f..1f)
        require(histogramDistanceThreshold in 0f..1f)
    }

    /**
     * Returns true when the signature distribution changes sharply enough to
     * stop export. Signatures contain 8-bit luma samples.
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
            absoluteDifference += kotlin.math.abs(old[index] - lumaSamples[index]).toLong()
        }
        val meanDifference = absoluteDifference.toFloat() / (old.size * 255f)
        val histogramDistance = chiSquareHistogramDistance(old, lumaSamples)
        val isCut = meanDifference >= meanDifferenceThreshold &&
            histogramDistance >= histogramDistanceThreshold

        // Do not replace the baseline on a cut: the caller stops export rather
        // than silently beginning a new identity-tracking segment.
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
