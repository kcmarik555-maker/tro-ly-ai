package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccPreprocessorTest {
    @Test
    fun convertsBgrToImageNetNormalizedRgbNchw() {
        val bgr = ByteArray(FaceOccPreprocessor.INPUT_ELEMENTS * 3)
        bgr[0] = 0
        bgr[1] = 0
        bgr[2] = 0xff.toByte()

        val input = FaceOccPreprocessor.inputNchwFromBgr(256, 256, bgr)
        val plane = FaceOccPreprocessor.INPUT_ELEMENTS
        assertEquals((1f - 0.485f) / 0.229f, input[0], 0.0001f)
        assertEquals((0f - 0.456f) / 0.224f, input[plane], 0.0001f)
        assertEquals((0f - 0.406f) / 0.225f, input[plane * 2], 0.0001f)
        assertEquals(FaceOccPreprocessor.INPUT_ELEMENTS * 3, input.size)
    }

    @Test
    fun rejectsWrongDimensions() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccPreprocessor.inputNchwFromBgr(128, 128, ByteArray(128 * 128 * 3))
        }
    }

    @Test
    fun rejectsMalformedBgrBuffer() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccPreprocessor.inputNchwFromBgr(256, 256, ByteArray(10))
        }
    }
}
