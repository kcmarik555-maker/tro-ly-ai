package vn.trolyai.app

import kotlin.math.hypot
import kotlin.math.min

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

        // Keep all intermediate arithmetic in Double. Multiplying a capped
        // Float velocity by a very long occlusion can still overflow to
        // infinity; infinity * a later zero scale would then become NaN.
        val width = box[2].toDouble() - box[0].toDouble()
        val height = box[3].toDouble() - box[1].toDouble()
        val diagonal = hypot(width, height).coerceAtLeast(1.0)
        val speed = hypot(velocityX.toDouble(), velocityY.toDouble())
        if (speed == 0.0) return box.copyOf()

        val cappedSpeed = min(speed, diagonal * MAX_STEP_DIAGONALS.toDouble())
        val distance = min(
            cappedSpeed * steps.toDouble(),
            diagonal * MAX_TOTAL_PREDICTION_DIAGONALS.toDouble()
        )
        val dx = velocityX.toDouble() / speed * distance
        val dy = velocityY.toDouble() / speed * distance
        return floatArrayOf(
            (box[0].toDouble() + dx).toFloat(),
            (box[1].toDouble() + dy).toFloat(),
            (box[2].toDouble() + dx).toFloat(),
            (box[3].toDouble() + dy).toFloat()
        )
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
            (currentBox[0].toDouble() + currentBox[2].toDouble()) -
                (previousBox[0].toDouble() + previousBox[2].toDouble())
            ) * 0.5 / elapsedFrames.toDouble()
        val measuredY = (
            (currentBox[1].toDouble() + currentBox[3].toDouble()) -
                (previousBox[1].toDouble() + previousBox[3].toDouble())
            ) * 0.5 / elapsedFrames.toDouble()
        val width = currentBox[2].toDouble() - currentBox[0].toDouble()
        val height = currentBox[3].toDouble() - currentBox[1].toDouble()
        val maxSpeed = hypot(width, height).coerceAtLeast(1.0) * MAX_STEP_DIAGONALS
        val measuredSpeed = hypot(measuredX, measuredY)
        val measuredScale = if (measuredSpeed > maxSpeed) maxSpeed / measuredSpeed else 1.0
        val blendedX = oldVelocityX.toDouble() * OLD_VELOCITY_WEIGHT +
            measuredX * measuredScale * (1.0 - OLD_VELOCITY_WEIGHT)
        val blendedY = oldVelocityY.toDouble() * OLD_VELOCITY_WEIGHT +
            measuredY * measuredScale * (1.0 - OLD_VELOCITY_WEIGHT)
        val blendedSpeed = hypot(blendedX, blendedY)
        val finalScale = if (blendedSpeed > maxSpeed) maxSpeed / blendedSpeed else 1.0
        return (blendedX * finalScale).toFloat() to (blendedY * finalScale).toFloat()
    }

    private const val MAX_STEP_DIAGONALS = 0.5
    private const val MAX_TOTAL_PREDICTION_DIAGONALS = 1.25
    private const val OLD_VELOCITY_WEIGHT = 0.5
}
