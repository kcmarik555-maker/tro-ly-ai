package vn.trolyai.app

/** Per-face temporal smoothing for target illumination statistics. */
internal class FaceColorTemporalSmoother(
    private val currentWeight: Double = 0.30,
    private val meanResetThreshold: Double = 48.0,
    private val stdResetThreshold: Double = 36.0
) {
    private var means: DoubleArray? = null
    private var stds: DoubleArray? = null

    init {
        require(currentWeight.isFinite() && currentWeight in 0.0..1.0)
        require(meanResetThreshold.isFinite() && meanResetThreshold > 0.0)
        require(stdResetThreshold.isFinite() && stdResetThreshold > 0.0)
    }

    @Synchronized
    fun update(currentMeans: DoubleArray, currentStds: DoubleArray): Pair<DoubleArray, DoubleArray> {
        require(currentMeans.size == 3 && currentStds.size == 3)
        require(currentMeans.all { it.isFinite() && it in 0.0..255.0 })
        require(currentStds.all { it.isFinite() && it >= 0.0 })
        val oldMeans = means
        val oldStds = stds
        if (oldMeans == null || oldStds == null ||
            currentMeans.indices.any { kotlin.math.abs(currentMeans[it] - oldMeans[it]) > meanResetThreshold ||
                kotlin.math.abs(currentStds[it] - oldStds[it]) > stdResetThreshold }) {
            means = currentMeans.copyOf()
            stds = currentStds.copyOf()
        } else {
            val nextMeans = DoubleArray(3) { oldMeans[it] * (1.0 - currentWeight) + currentMeans[it] * currentWeight }
            val nextStds = DoubleArray(3) { oldStds[it] * (1.0 - currentWeight) + currentStds[it] * currentWeight }
            means = nextMeans
            stds = nextStds
        }
        return Pair(means!!.copyOf(), stds!!.copyOf())
    }

    @Synchronized
    fun reset() {
        means = null
        stds = null
    }
}
