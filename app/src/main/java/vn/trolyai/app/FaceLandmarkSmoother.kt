package vn.trolyai.app

import kotlin.math.hypot

/**
 * Reduces frame-to-frame landmark jitter without dragging fast-moving faces.
 * Coordinates are in source-frame pixels, not normalized crop coordinates.
 */
internal object FaceLandmarkSmoother {
    fun smooth(
        previous: List<FaceAlignment.Point>,
        current: List<FaceAlignment.Point>,
        currentWeight: Float = 0.65f,
        resetThresholdPx: Float
    ): List<FaceAlignment.Point> {
        require(previous.size == 5 && current.size == 5) {
            "Làm mượt landmark cần đúng 5 điểm ở cả hai khung hình."
        }
        require(currentWeight.isFinite() && currentWeight in 0f..1f)
        require(resetThresholdPx.isFinite() && resetThresholdPx > 0f)
        require((previous + current).all { it.x.isFinite() && it.y.isFinite() }) {
            "Landmark chứa giá trị không hữu hạn."
        }

        // A large displacement is likely genuine motion, a shot change, or a
        // new association. Do not smooth across it: temporal lag is worse than jitter.
        val largestJump = previous.indices.maxOf { index ->
            val dx = (current[index].x - previous[index].x).toDouble()
            val dy = (current[index].y - previous[index].y).toDouble()
            hypot(dx, dy).toFloat()
        }
        if (largestJump > resetThresholdPx) return current.toList()

        val previousWeight = 1f - currentWeight
        return previous.indices.map { index ->
            FaceAlignment.Point(
                previous[index].x * previousWeight + current[index].x * currentWeight,
                previous[index].y * previousWeight + current[index].y * currentWeight
            )
        }
    }
}
