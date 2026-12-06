package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceTrackMotionTest {
    @Test
    fun predictsFacePositionUsingBoundedVelocity() {
        val box = floatArrayOf(10f, 20f, 50f, 60f)
        val predicted = FaceTrackMotion.predictBox(box, 5f, -2f, steps = 2)
        assertArrayEquals(floatArrayOf(20f, 16f, 60f, 56f), predicted, 0.0001f)
    }

    @Test
    fun capsPredictionSpeedToHalfFaceDiagonalPerFrame() {
        val box = floatArrayOf(0f, 0f, 30f, 40f)
        val predicted = FaceTrackMotion.predictBox(box, 100f, 0f, steps = 1)
        assertEquals(25f, predicted[0], 0.0001f)
        assertEquals(55f, predicted[2], 0.0001f)
    }

    @Test
    fun estimatesVelocityAcrossMissedFramesAndSmoothsIt() {
        val previous = floatArrayOf(0f, 0f, 40f, 40f)
        val current = floatArrayOf(20f, 10f, 60f, 50f)
        val velocity = FaceTrackMotion.updateVelocity(
            previous, current, elapsedFrames = 2,
            oldVelocityX = 0f, oldVelocityY = 0f
        )
        assertEquals(5f, velocity.first, 0.0001f)
        assertEquals(2.5f, velocity.second, 0.0001f)
    }

    @Test
    fun capsAccumulatedPredictionAfterLongOcclusion() {
        val box = floatArrayOf(0f, 0f, 30f, 40f) // diagonal = 50px
        val predicted = FaceTrackMotion.predictBox(box, 25f, 0f, steps = 8)
        assertEquals(62.5f, predicted[0], 0.0001f)
        assertEquals(92.5f, predicted[2], 0.0001f)
    }

    @Test
    fun extremeOcclusionAndVelocityNeverProduceNonFiniteCoordinates() {
        val box = floatArrayOf(0f, 0f, 30f, 40f)
        val predicted = FaceTrackMotion.predictBox(
            box, Float.MAX_VALUE, Float.MAX_VALUE, steps = Int.MAX_VALUE
        )
        assertTrue(predicted.all(Float::isFinite))
        val displacement = kotlin.math.hypot(predicted[0].toDouble(), predicted[1].toDouble())
        assertEquals(62.5, displacement, 0.001)
    }

    @Test
    fun smoothedVelocityRemainsBoundedEvenWithExtremePriorVelocity() {
        val box = floatArrayOf(0f, 0f, 30f, 40f)
        val velocity = FaceTrackMotion.updateVelocity(
            box, box, elapsedFrames = 1,
            oldVelocityX = Float.MAX_VALUE, oldVelocityY = Float.MAX_VALUE
        )
        assertTrue(velocity.first.isFinite() && velocity.second.isFinite())
        assertTrue(kotlin.math.hypot(velocity.first.toDouble(), velocity.second.toDouble()) <= 25.001)
    }

    @Test
    fun zeroStepsReturnsUnchangedCopy() {
        val box = floatArrayOf(1f, 2f, 11f, 12f)
        val predicted = FaceTrackMotion.predictBox(box, 5f, 5f, steps = 0)
        assertArrayEquals(box, predicted, 0f)
    }
}
