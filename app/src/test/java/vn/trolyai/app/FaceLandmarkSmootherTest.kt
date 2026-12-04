package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Test

class FaceLandmarkSmootherTest {
    @Test fun smoothsSmallFrameToFrameLandmarkJitter() {
        val previous = List(5) { index ->
            FaceAlignment.Point(index * 10f, index * 5f)
        }
        val current = previous.map {
            FaceAlignment.Point(it.x + 2f, it.y - 2f)
        }
        val result = FaceLandmarkSmoother.smooth(
            previous, current, currentWeight = 0.65f, resetThresholdPx = 20f
        )
        assertEquals(1.3f, result[0].x, 1e-4f)
        assertEquals(-1.3f, result[0].y, 1e-4f)
    }

    @Test fun doesNotLagBehindLargeRealMotion() {
        val previous = List(5) { index ->
            FaceAlignment.Point(index * 10f, index * 5f)
        }
        val current = previous.map {
            FaceAlignment.Point(it.x + 30f, it.y)
        }
        val result = FaceLandmarkSmoother.smooth(
            previous, current, currentWeight = 0.65f, resetThresholdPx = 20f
        )
        assertEquals(current, result)
    }

    @Test fun rejectsMalformedLandmarkSets() {
        val one = listOf(FaceAlignment.Point(1f, 1f))
        assertThrowsIllegalArgument { FaceLandmarkSmoother.smooth(one, one, resetThresholdPx = 4f) }
    }

    private fun assertThrowsIllegalArgument(block: () -> Unit) {
        try {
            block()
            throw AssertionError("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
            // expected
        }
    }
}
