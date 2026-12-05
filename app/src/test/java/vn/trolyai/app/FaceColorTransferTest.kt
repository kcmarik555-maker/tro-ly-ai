package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Test

class FaceColorTransferTest {
    @Test fun zeroFeatherLeavesPixelUnchanged() {
        assertEquals(90.0, FaceColorTransfer.apply(90.0, 80.0, 20.0, 120.0, 30.0, 0.0), 0.0)
    }

    @Test fun identicalStatisticsLeavePixelUnchanged() {
        assertEquals(90.0, FaceColorTransfer.apply(90.0, 80.0, 20.0, 80.0, 20.0, 1.0), 1e-9)
    }

    @Test fun clampsContrastScaleAndOutputRange() {
        val result = FaceColorTransfer.apply(
            255.0, 0.0, 2.0, 255.0, 1000.0, 1.0, strength = 1.0
        )
        assertEquals(255.0, result, 0.0)
    }

    @Test fun weakSourceVarianceDoesNotAmplifyNoise() {
        val result = FaceColorTransfer.apply(
            110.0, 100.0, 0.5, 130.0, 40.0, 1.0, strength = 1.0
        )
        assertEquals(140.0, result, 1e-9)
    }

    @Test fun partialFeatherBlendsCorrectionGradually() {
        val edge = FaceColorTransfer.apply(100.0, 100.0, 20.0, 140.0, 20.0, 0.5, 1.0)
        assertEquals(120.0, edge, 1e-9)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFiniteStatistics() {
        FaceColorTransfer.apply(100.0, Double.NaN, 20.0, 140.0, 20.0, 1.0)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNegativeStandardDeviation() {
        FaceColorTransfer.apply(100.0, 100.0, -1.0, 140.0, 20.0, 1.0)
    }
}
