package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceSwapImageSamplingTest {
    @Test fun keepsDetectionDimensionAtOrBelowLimit() {
        val sample = FaceSwapImageSampling.chooseInSampleSize(4032, 3024, 1280)
        assertTrue((4032L + sample - 1) / sample <= 1280)
        assertTrue((3024L + sample - 1) / sample <= 1280)
        assertEquals(4, sample)
    }

    @Test fun respectsFourMegapixelBudgetForOddDimensions() {
        val sample = FaceSwapImageSampling.chooseInSampleSize(
            4033, 3025, 4096, 4_000_000L
        )
        val width = (4033L + sample - 1) / sample
        val height = (3025L + sample - 1) / sample
        assertTrue(width * height <= 4_000_000L)
    }

    @Test fun choosesNoDownsampleWhenAlreadyWithinBudget() {
        assertEquals(1, FaceSwapImageSampling.chooseInSampleSize(1000, 800, 1280, 4_000_000L))
    }

    @Test fun rejectsInvalidDimensionsAndBudget() {
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            FaceSwapImageSampling.chooseInSampleSize(0, 100, 1280)
        }
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            FaceSwapImageSampling.chooseInSampleSize(100, 100, 1280, 0L)
        }
    }
}
