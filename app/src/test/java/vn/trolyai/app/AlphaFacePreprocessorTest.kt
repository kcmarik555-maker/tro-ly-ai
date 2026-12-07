package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class AlphaFacePreprocessorTest {
    @Test fun convertsInterleavedBgrToRgbNchwAndScalesToZeroOne() {
        val pixels = ByteArray(256 * 256 * 3)
        // Pixel zero is B=10, G=20, R=255.
        pixels[0] = 10
        pixels[1] = 20
        pixels[2] = 0xff.toByte()
        val tensor = AlphaFacePreprocessor.targetNchwFromBgr(256, 256, pixels)
        val plane = 256 * 256
        assertEquals(1f, tensor[0], 1e-6f)
        assertEquals(20f / 255f, tensor[plane], 1e-6f)
        assertEquals(10f / 255f, tensor[plane * 2], 1e-6f)
    }

    @Test fun preservesRaw512DimensionalEmbedding() {
        val embedding = FloatArray(512) { it / 10f }
        assertArrayEquals(embedding, AlphaFacePreprocessor.sourceEmbedding512(embedding), 0f)
    }

    @Test fun returnsIndependentCopyOfRawEmbedding() {
        val original = FloatArray(512) { it / 512f }
        val prepared = AlphaFacePreprocessor.sourceEmbedding512(original)
        prepared[0] = 99f
        assertEquals(0f, original[0], 0f)
        assertEquals(1f / 512f, original[1], 0f)
    }

    @Test fun rejectsWrongCropSizeAndWrongEmbeddingSize() {
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePreprocessor.targetNchwFromBgr(112, 112, ByteArray(112 * 112 * 3))
        }
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePreprocessor.sourceEmbedding512(FloatArray(511))
        }
    }

    @Test fun rejectsNonFiniteEmbedding() {
        val embedding = FloatArray(512)
        embedding[17] = Float.NaN
        assertThrows(IllegalArgumentException::class.java) {
            AlphaFacePreprocessor.sourceEmbedding512(embedding)
        }
    }
}
