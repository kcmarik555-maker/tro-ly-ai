package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class AlphaFacePostprocessorTest {
    @Test fun convertsRgbNchwToInterleavedBgrAndClampsToByteRange() {
        val plane = 256 * 256
        val output = FloatArray(plane * 3)
        output[0] = 1.0f
        output[plane] = 0.5f
        output[plane * 2] = -0.2f
        val bgr = AlphaFacePostprocessor.outputRgbNchwToBgr8(output)
        assertEquals(0, bgr[0].toInt() and 0xff)
        assertEquals(128, bgr[1].toInt() and 0xff)
        assertEquals(255, bgr[2].toInt() and 0xff)
    }

    @Test fun rejectsWrongOutputSizeAndNonFiniteValues() {
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePostprocessor.outputRgbNchwToBgr8(FloatArray(10))
        }
        val output = FloatArray(256 * 256 * 3)
        output[9] = Float.POSITIVE_INFINITY
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePostprocessor.outputRgbNchwToBgr8(output)
        }
    }
}
