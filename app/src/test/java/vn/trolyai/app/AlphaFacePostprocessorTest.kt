package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class AlphaFacePostprocessorTest {
    private val shape = longArrayOf(1L, 3L, 256L, 256L)
    private val plane = 256 * 256

    @Test fun convertsRgbNchwToInterleavedBgr() {
        val output = FloatArray(plane * 3)
        output[0] = 1f
        output[plane] = 0.5f
        output[2 * plane] = 0f

        val bgr = AlphaFacePostprocessor.toBgrBytes(shape, output)
        assertArrayEquals(byteArrayOf(0, 128.toByte(), 255.toByte()), bgr.copyOfRange(0, 3))
    }

    @Test fun clipsFiniteOutputToByteRange() {
        val output = FloatArray(plane * 3)
        output[0] = 2f
        output[plane] = -1f
        output[2 * plane] = 0.25f

        val bgr = AlphaFacePostprocessor.toBgrBytes(shape, output)
        assertArrayEquals(byteArrayOf(64, 0, 255.toByte()), bgr.copyOfRange(0, 3))
    }

    @Test fun rejectsUnexpectedOutputShape() {
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePostprocessor.toBgrBytes(longArrayOf(1L, 3L, 1L, plane.toLong()), FloatArray(plane * 3))
        }
    }

    @Test fun rejectsNonFiniteOutput() {
        val output = FloatArray(plane * 3)
        output[42] = Float.POSITIVE_INFINITY
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePostprocessor.toBgrBytes(shape, output)
        }
    }

    @Test fun rejectsWrongOutputElementCount() {
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePostprocessor.toBgrBytes(shape, FloatArray(plane * 3 - 1))
        }
    }
}
