package vn.trolyai.app

import kotlin.math.hypot

/** Per-track temporal stabilization for normalized Face Mesh landmarks. */
internal object FaceMeshTemporalSmoother {
    fun smooth(
        previous: List<FaceLandmarkAnalyzer.Point>?,
        current: List<FaceLandmarkAnalyzer.Point>,
        imageWidth: Int,
        imageHeight: Int,
        currentWeight: Float = 0.75f,
        resetThresholdPx: Float
    ): List<FaceLandmarkAnalyzer.Point> {
        require(imageWidth > 0 && imageHeight > 0)
        require(current.size >= 468 && current.all { it.x.isFinite() && it.y.isFinite() && it.z.isFinite() })
        require(currentWeight.isFinite() && currentWeight in 0f..1f)
        require(resetThresholdPx.isFinite() && resetThresholdPx > 0f)
        if (previous == null || previous.size != current.size ||
            previous.any { !it.x.isFinite() || !it.y.isFinite() || !it.z.isFinite() }
        ) return current.toList()

        val largestJump = current.indices.maxOf { index ->
            val dx = (current[index].x - previous[index].x) * imageWidth
            val dy = (current[index].y - previous[index].y) * imageHeight
            hypot(dx.toDouble(), dy.toDouble()).toFloat()
        }
        // Reset immediately after a cut, reassociation, or large genuine motion.
        if (largestJump > resetThresholdPx) return current.toList()

        val previousWeight = 1f - currentWeight
        return current.indices.map { index ->
            val old = previous[index]
            val now = current[index]
            FaceLandmarkAnalyzer.Point(
                old.x * previousWeight + now.x * currentWeight,
                old.y * previousWeight + now.y * currentWeight,
                old.z * previousWeight + now.z * currentWeight
            )
        }
    }
}
