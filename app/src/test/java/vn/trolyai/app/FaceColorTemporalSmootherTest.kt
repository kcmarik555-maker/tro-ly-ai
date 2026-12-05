package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Test

class FaceColorTemporalSmootherTest {
    @Test fun smoothsSmallFrameToFrameIlluminationChanges() {
        val smoother = FaceColorTemporalSmoother(currentWeight = 0.25)
        smoother.update(doubleArrayOf(100.0, 110.0, 120.0), doubleArrayOf(20.0, 22.0, 24.0))
        val result = smoother.update(doubleArrayOf(120.0, 130.0, 140.0), doubleArrayOf(24.0, 26.0, 28.0))
        assertEquals(105.0, result.first[0], 1e-9)
        assertEquals(21.0, result.second[0], 1e-9)
    }

    @Test fun resetsOnAbruptLightingChange() {
        val smoother = FaceColorTemporalSmoother()
        smoother.update(doubleArrayOf(80.0, 90.0, 100.0), doubleArrayOf(20.0, 20.0, 20.0))
        val result = smoother.update(doubleArrayOf(180.0, 190.0, 200.0), doubleArrayOf(20.0, 20.0, 20.0))
        assertEquals(180.0, result.first[0], 0.0)
    }

    @Test fun resetDiscardsPreviousFrameStatistics() {
        val smoother = FaceColorTemporalSmoother()
        smoother.update(doubleArrayOf(80.0, 90.0, 100.0), doubleArrayOf(20.0, 20.0, 20.0))
        smoother.reset()
        val result = smoother.update(doubleArrayOf(140.0, 150.0, 160.0), doubleArrayOf(30.0, 30.0, 30.0))
        assertEquals(140.0, result.first[0], 0.0)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMalformedStatistics() {
        FaceColorTemporalSmoother().update(doubleArrayOf(1.0), doubleArrayOf(2.0))
    }
}
