package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccPostprocessorTest {
    @Test
    fun zeroLogitMatchesCanonicalStrictThresholdAsNotVisible() {
        val logits = FloatArray(FaceOccPostprocessor.MASK_ELEMENTS)
        val probabilities = FaceOccPostprocessor.probabilitiesFromLogits(logits)
        val mask = FaceOccPostprocessor.visibleMaskFromLogits(logits)
        assertEquals(0.5f, probabilities[0], 0.000001f)
        assertEquals(0, mask[0].toInt() and 0xff)
    }

    @Test
    fun tinyPositiveLogitRemainsVisibleDespiteFloatProbabilityRounding() {
        val logits = FloatArray(FaceOccPostprocessor.MASK_ELEMENTS)
        logits[0] = Float.MIN_VALUE
        logits[1] = -Float.MIN_VALUE
        val probabilities = FaceOccPostprocessor.probabilitiesFromLogits(logits)
        assertEquals(0.5f, probabilities[0], 0f)
        assertEquals(255, FaceOccPostprocessor.visibleMaskFromLogits(logits)[0].toInt() and 0xff)
        assertEquals(0, FaceOccPostprocessor.visibleMaskFromLogits(logits)[1].toInt() and 0xff)
    }

    @Test
    fun separatesVisibleAndOccludedPixelsAtHalfThreshold() {
        val logits = FloatArray(FaceOccPostprocessor.MASK_ELEMENTS)
        logits[0] = 4f
        logits[1] = -4f
        val mask = FaceOccPostprocessor.visibleMaskFromLogits(logits)
        assertEquals(255, mask[0].toInt() and 0xff)
        assertEquals(0, mask[1].toInt() and 0xff)
    }

    @Test
    fun thresholdEndpointsHaveMathematicallyStrictBehavior() {
        val logits = FloatArray(FaceOccPostprocessor.MASK_ELEMENTS)
        logits[0] = 1f
        assertEquals(255, FaceOccPostprocessor.visibleMaskFromLogits(logits, 0f)[0].toInt() and 0xff)
        assertEquals(0, FaceOccPostprocessor.visibleMaskFromLogits(logits, 1f)[0].toInt() and 0xff)
    }

    @Test
    fun usesStableSigmoidForLargeFiniteLogits() {
        val logits = FloatArray(FaceOccPostprocessor.MASK_ELEMENTS)
        logits[0] = Float.MAX_VALUE
        logits[1] = -Float.MAX_VALUE
        val probabilities = FaceOccPostprocessor.probabilitiesFromLogits(logits)
        assertEquals(1f, probabilities[0], 0f)
        assertEquals(0f, probabilities[1], 0f)
    }

    @Test
    fun rejectsWrongOutputSize() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccPostprocessor.probabilitiesFromLogits(FloatArray(10))
        }
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccPostprocessor.visibleMaskFromLogits(FloatArray(10))
        }
    }

    @Test
    fun rejectsNonFiniteLogits() {
        val logits = FloatArray(FaceOccPostprocessor.MASK_ELEMENTS)
        logits[100] = Float.NaN
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccPostprocessor.visibleMaskFromLogits(logits)
        }
    }

    @Test
    fun rejectsInvalidProbabilityThreshold() {
        val logits = FloatArray(FaceOccPostprocessor.MASK_ELEMENTS)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccPostprocessor.visibleMaskFromLogits(logits, Float.NaN)
        }
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccPostprocessor.visibleMaskFromLogits(logits, 1.1f)
        }
    }
}
