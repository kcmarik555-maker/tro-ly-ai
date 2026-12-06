package vn.trolyai.app

/**
 * Per-track temporal stabilizer for crop-aligned 8-bit alpha masks.
 *
 * Small frame-to-frame mask fluctuations are blended. Large per-pixel changes
 * are accepted immediately so a newly appearing hand/occluder does not leave
 * a translucent ghost behind. Reset on track loss or missing mask.
 */
internal class FaceMaskTemporalSmoother(
    private val currentWeight: Float = 0.70f,
    private val immediateChangeThreshold: Int = 72
) {
    private var previous: ByteArray? = null

    init {
        require(currentWeight.isFinite() && currentWeight in 0f..1f)
        require(immediateChangeThreshold in 1..255)
    }

    @Synchronized
    fun smooth(current: ByteArray): ByteArray {
        require(current.isNotEmpty()) { "Mặt nạ hiện tại không được rỗng." }
        val old = previous
        if (old == null || old.size != current.size) {
            previous = current.copyOf()
            return current.copyOf()
        }
        val previousWeight = 1f - currentWeight
        val result = ByteArray(current.size)
        for (index in current.indices) {
            val now = current[index].toInt() and 0xff
            val before = old[index].toInt() and 0xff
            val delta = kotlin.math.abs(now - before)
            val value = if (delta >= immediateChangeThreshold) {
                now
            } else {
                (before * previousWeight + now * currentWeight + 0.5f)
                    .toInt().coerceIn(0, 255)
            }
            result[index] = value.toByte()
        }
        previous = result.copyOf()
        return result
    }

    @Synchronized
    fun reset() {
        previous = null
    }
}
