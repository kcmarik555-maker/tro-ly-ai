package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccMaskRefinerTest {
    @Test fun positiveHighConfidenceLogitsPreserveMeshAlpha() {
        val mesh = ByteArray(FaceOccMaskRefiner.PIXELS) { 200.toByte() }
        val logits = FloatArray(FaceOccMaskRefiner.PIXELS) { 12f }
        val result = FaceOccMaskRefiner.refineAlpha(mesh, logits)
        assertEquals(200, result[0].toInt() and 0xff)
    }

    @Test fun nonPositiveLogitsSuppressOccludedPixelsIncludingExactZero() {
        val mesh = ByteArray(FaceOccMaskRefiner.PIXELS) { 255.toByte() }
        val logits = FloatArray(FaceOccMaskRefiner.PIXELS) { 8f }
        logits[0] = 0f
        logits[1] = -0.001f
        val result = FaceOccMaskRefiner.refineAlpha(mesh, logits)
        assertEquals(0, result[0].toInt() and 0xff)
        assertEquals(0, result[1].toInt() and 0xff)
        assertEquals(255, result[2].toInt() and 0xff)
    }

    @Test fun lowPositiveConfidenceSoftensTheExistingAlpha() {
        val mesh = ByteArray(FaceOccMaskRefiner.PIXELS) { 255.toByte() }
        val logits = FloatArray(FaceOccMaskRefiner.PIXELS) { 0.1f }
        val result = FaceOccMaskRefiner.refineAlpha(mesh, logits)
        val alpha = result[0].toInt() and 0xff
        assertEquals(134, alpha)
    }

    @Test fun transparentMeshPixelsRemainTransparent() {
        val mesh = ByteArray(FaceOccMaskRefiner.PIXELS)
        val logits = FloatArray(FaceOccMaskRefiner.PIXELS) { 10f }
        val result = FaceOccMaskRefiner.refineAlpha(mesh, logits)
        assertEquals(0, result[1234].toInt() and 0xff)
    }

    @Test fun rejectsMalformedAndNonFiniteInputs() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskRefiner.refineAlpha(byteArrayOf(1), FloatArray(FaceOccMaskRefiner.PIXELS))
        }
        val logits = FloatArray(FaceOccMaskRefiner.PIXELS)
        logits[17] = Float.NaN
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskRefiner.refineAlpha(ByteArray(FaceOccMaskRefiner.PIXELS), logits)
        }
    }
}
