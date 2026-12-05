package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test

class FaceMeshTemporalSmootherTest {
    private fun points(x: Float) = List(478) {
        FaceLandmarkAnalyzer.Point(x, 0.4f, 0.1f)
    }

    @Test fun smoothsSmallFrameToFrameJitter() {
        val result = FaceMeshTemporalSmoother.smooth(
            points(0.5f), points(0.51f), 1000, 1000,
            currentWeight = 0.5f, resetThresholdPx = 30f
        )
        assertEquals(0.505f, result[0].x, 0.00001f)
    }

    @Test fun resetsOnLargeMotionInsteadOfDraggingFace() {
        val current = points(0.7f)
        val result = FaceMeshTemporalSmoother.smooth(
            points(0.5f), current, 1000, 1000,
            currentWeight = 0.5f, resetThresholdPx = 30f
        )
        assertEquals(0.7f, result[0].x, 0.00001f)
    }

    @Test fun firstFramePassesThrough() {
        val current = points(0.3f)
        val result = FaceMeshTemporalSmoother.smooth(
            null, current, 640, 480, resetThresholdPx = 20f
        )
        assertEquals(current, result)
    }
}
