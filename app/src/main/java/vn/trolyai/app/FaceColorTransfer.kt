package vn.trolyai.app

import kotlin.math.max

/** Pure, bounded per-channel transfer; kept separate for deterministic JVM tests. */
internal object FaceColorTransfer {
    fun apply(
        value: Double,
        sourceMean: Double,
        sourceStd: Double,
        targetMean: Double,
        targetStd: Double,
        feather: Double,
        strength: Double = 0.65
    ): Double {
        require(listOf(value, sourceMean, sourceStd, targetMean, targetStd, feather, strength)
            .all { it.isFinite() })
        require(sourceStd >= 0.0 && targetStd >= 0.0)
        val amount = (feather.coerceIn(0.0, 1.0) * strength.coerceIn(0.0, 1.0))
        if (amount == 0.0) return value
        val scale = if (sourceStd >= 2.0) {
            (targetStd / max(sourceStd, 2.0)).coerceIn(0.65, 1.5)
        } else {
            1.0
        }
        val transferred = (value - sourceMean) * scale + targetMean
        return (value * (1.0 - amount) + transferred * amount).coerceIn(0.0, 255.0)
    }
}
