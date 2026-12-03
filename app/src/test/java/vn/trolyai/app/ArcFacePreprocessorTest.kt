package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ArcFacePreprocessorTest {
    @Test
    fun normalizes512DimensionalEmbeddingToUnitLength() {
        val raw = FloatArray(512) { 2f }
        val normalized = ArcFacePreprocessor.normalizeEmbedding(raw)
        assertEquals(512, normalized.size)
        val norm = kotlin.math.sqrt(normalized.sumOf { it.toDouble() * it.toDouble() })
        assertEquals(1.0, norm, 1e-6)
        assertTrue(normalized.all { it > 0f })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsWrongEmbeddingLength() {
        ArcFacePreprocessor.normalizeEmbedding(FloatArray(511) { 1f })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsZeroEmbedding() {
        ArcFacePreprocessor.normalizeEmbedding(FloatArray(512))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFiniteEmbedding() {
        val raw = FloatArray(512) { 1f }
        raw[7] = Float.NaN
        ArcFacePreprocessor.normalizeEmbedding(raw)
    }
}
