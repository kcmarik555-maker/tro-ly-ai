package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class FaceIdentityMatcherTest {
    private fun vector(index: Int): FloatArray =
        FloatArray(512).also { it[index] = 1f }

    @Test
    fun identicalEmbeddingsHaveUnitSimilarity() {
        assertEquals(1f, FaceIdentityMatcher.cosineSimilarity(vector(3), vector(3)), 1e-6f)
    }

    @Test
    fun choosesBestIdentityCandidate() {
        val result = FaceIdentityMatcher.bestMatch(
            vector(5), listOf(vector(7), vector(5), vector(9)),
            minimumSimilarity = 0.8f
        )
        assertEquals(1, result?.candidateIndex)
        assertEquals(1f, result?.cosineSimilarity ?: 0f, 1e-6f)
    }

    @Test
    fun rejectsCandidatesBelowThreshold() {
        assertNull(FaceIdentityMatcher.bestMatch(
            vector(0), listOf(vector(1)), minimumSimilarity = 0.4f
        ))
    }

    @Test
    fun rejectsAmbiguousTopCandidates() {
        val first = FloatArray(512) { 0f }.also { it[0] = 1f }
        val almostFirst = FloatArray(512) { 0f }.also {
            it[0] = 0.999f
            it[1] = 0.0447f
        }
        val result = FaceIdentityMatcher.bestMatch(
            first, listOf(first, almostFirst),
            minimumSimilarity = 0.8f, minimumMargin = 0.05f
        )
        assertNull(result)
    }

    @Test
    fun cosineSimilarityIsScaleInvariantForNonZeroEmbeddings() {
        val first = FloatArray(512).also { it[0] = 1f; it[1] = 2f }
        val scaled = FloatArray(512).also { it[0] = 7f; it[1] = 14f }
        assertEquals(1f, FaceIdentityMatcher.cosineSimilarity(first, scaled), 1e-6f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsZeroNormEmbedding() {
        FaceIdentityMatcher.cosineSimilarity(FloatArray(512), vector(0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsWrongEmbeddingSize() {
        FaceIdentityMatcher.cosineSimilarity(FloatArray(10), FloatArray(512))
    }
}
