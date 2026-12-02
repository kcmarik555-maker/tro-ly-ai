package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Test

class ScrfdPreprocessorTest {
    @Test
    fun doesNotUpscaleSmallImages() {
        val size = ScrfdPreprocessor.restrictedSize(320, 240, 640, 640)
        assertEquals(320, size.width)
        assertEquals(240, size.height)
    }

    @Test
    fun scalesWideImageToFitAndPreservesAspectRatio() {
        val size = ScrfdPreprocessor.restrictedSize(1920, 1080, 640, 640)
        assertEquals(640, size.width)
        assertEquals(360, size.height)
    }

    @Test
    fun scalesTallImageToFitAndPreservesAspectRatio() {
        val size = ScrfdPreprocessor.restrictedSize(720, 1280, 640, 640)
        assertEquals(360, size.width)
        assertEquals(640, size.height)
    }

    @Test
    fun rejectsInvalidDimensions() {
        val error = runCatching {
            ScrfdPreprocessor.restrictedSize(0, 100, 640, 640)
        }.exceptionOrNull()
        org.junit.Assert.assertTrue(error is IllegalArgumentException)
    }
}
