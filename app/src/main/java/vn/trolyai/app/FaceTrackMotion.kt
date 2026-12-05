package vn.trolyai.app

import kotlin.math.hypot

/**
 * Short-horizon constant-velocity prediction for frame-to-frame face matching.
 * Motion is capped to half a face diagonal per frame to avoid runaway tracks.
 */
internal object FaceTrackMotion {
    fun predictBox(
        box: FloatArray,
        velocityX: Float,
        velocityY: Float,
        steps: Int
    ): FloatArray {
        require(box.size == 4 && box.all(Float::isFinite))
        require(velocityX.isFinite() && velocityY.isFinite() && steps >= 0)
        require(box[2] > box[0] && box[3] > box[1])
        if (steps == 0) return box.copyOf()

        val diagonal = hypot(
            (box[2] - box[0]).toDouble(),
            (box[3] - box[1]).toDouble()
        ).toFloat().coerceAtLeast(1f)
        val maxStep = diagonal * MAX_STEP_DIAGONALS
        val speed = hypot(velocityX.toDouble(), velocityY.toDouble()).toFloat()
        val scale = if (speed > maxStep) maxStep / speed else 1f
        // A long occlusion must not extrapolate a face several screen widths
        // away. Keep the per-frame speed bound, then cap the accumulated
        // prediction horizon to 1.25 face diagonals.
        var dx = velocityX * scale * steps
        var dy = velocityY * scale * steps
        val displacement = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        val maxDisplacement = diagonal * MAX_TOTAL_PREDICTION_DIAGONALS
        if (displacement > maxDisplacement) {
            val totalScale = maxDisplacement / displacement
            dx *= totalScale
            dy *= totalScale
        }
        return floatArrayOf(box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
    }

    /** Blend measured per-frame center displacement into the running velocity. */
    fun updateVelocity(
        previousBox: FloatArray,
        currentBox: FloatArray,
        elapsedFrames: Int,
        oldVelocityX: Float,
        oldVelocityY: Float
    ): Pair<Float, Float> {
        require(previousBox.size == 4 && currentBox.size == 4)
        require(previousBox.all(Float::isFinite) && currentBox.all(Float::isFinite))
        require(previousBox[2] > previousBox[0] && previousBox[3] > previousBox[1])
        require(currentBox[2] > currentBox[0] && currentBox[3] > currentBox[1])
        require(elapsedFrames > 0 && oldVelocityX.isFinite() && oldVelocityY.isFinite())

        val measuredX = (
            (currentBox[0] + currentBox[2]) - (previousBox[0] + previousBox[2])
            ) * 0.5f / elapsedFrames
        val measuredY = (
            (currentBox[1] + currentBox[3]) - (previousBox[1] + previousBox[3])
            ) * 0.5f / elapsedFrames
        val diagonal = kotlin.math.hypot(
            (currentBox[2] - currentBox[0]).toDouble(),
            (currentBox[3] - currentBox[1]).toDouble()
        ).toFloat().coerceAtLeast(1f)
        val maxSpeed = diagonal * MAX_STEP_DIAGONALS
        val measuredSpeed = hypot(measuredX.toDouble(), measuredY.toDouble()).toFloat()
        val scale = if (measuredSpeed > maxSpeed) maxSpeed / measuredSpeed else 1f
        val x = oldVelocityX * OLD_VELOCITY_WEIGHT + measuredX * scale * (1f - OLD_VELOCITY_WEIGHT)
        val y = oldVelocityY * OLD_VELOCITY_WEIGHT + measuredY * scale * (1f - OLD_VELOCITY_WEIGHT)
        return x to y
    }

    private const val MAX_STEP_DIAGONALS = 0.5f
    private const val MAX_TOTAL_PREDICTION_DIAGONALS = 1.25f
    private const val OLD_VELOCITY_WEIGHT = 0.5f
}
