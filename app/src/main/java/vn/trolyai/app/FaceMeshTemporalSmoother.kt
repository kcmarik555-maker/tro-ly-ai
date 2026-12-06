package vn.trolyai.app

import kotlin.math.hypot
import kotlin.math.max

/** Per-track temporal stabilization with robust per-landmark outlier handling. */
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

        // Estimate global face movement from the median landmark displacement.
        // A single bad landmark can no longer reset smoothing for the whole face.
        val deltaX = FloatArray(current.size) { index ->
            (current[index].x - previous[index].x) * imageWidth
        }
        val deltaY = FloatArray(current.size) { index ->
            (current[index].y - previous[index].y) * imageHeight
        }
        val globalX = median(deltaX)
        val globalY = median(deltaY)
        if (hypot(globalX.toDouble(), globalY.toDouble()) > resetThresholdPx) {
            // A scene cut, track reassociation, or large genuine head movement.
            return current.toList()
        }

        val outlierThresholdPx = max(MIN_OUTLIER_THRESHOLD_PX, resetThresholdPx * OUTLIER_THRESHOLD_RATIO)
        val previousWeight = 1f - currentWeight
        return current.indices.map { index ->
            val old = previous[index]
            val now = current[index]
            val residualX = deltaX[index] - globalX
            val residualY = deltaY[index] - globalY
            // Keep an isolated fast-moving/noisy landmark at its measured
            // position rather than dragging it behind the previous frame.
            if (hypot(residualX.toDouble(), residualY.toDouble()) > outlierThresholdPx) {
                now
            } else {
                FaceLandmarkAnalyzer.Point(
                    old.x * previousWeight + now.x * currentWeight,
                    old.y * previousWeight + now.y * currentWeight,
                    old.z * previousWeight + now.z * currentWeight
                )
            }
        }
    }

    private fun median(values: FloatArray): Float {
        val sorted = values.clone()
        sorted.sort()
        val middle = sorted.size / 2
        return if (sorted.size % 2 == 0) {
            (sorted[middle - 1].toDouble() + sorted[middle].toDouble()).div(2.0).toFloat()
        } else {
            sorted[middle]
        }
    }

    private const val MIN_OUTLIER_THRESHOLD_PX = 4f
    private const val OUTLIER_THRESHOLD_RATIO = 0.5f
}
