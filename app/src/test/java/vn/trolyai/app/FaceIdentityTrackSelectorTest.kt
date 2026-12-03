package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class FaceIdentityTrackSelectorTest {
    private fun vector(index: Int): FloatArray =
        FloatArray(512).also { it[index] = 1f }

    @Test
    fun followsSelectedIdentityAcrossChangingDetectionOrder() {
        val selector = FaceIdentityTrackSelector(vector(4), minimumSimilarity = 0.8f)
        val result = selector.selectFrameFace(listOf(vector(9), vector(4), vector(2)))
        assertEquals(1, result?.candidateIndex)
    }

    @Test
    fun doesNotSelectAnotherPersonWhenReferenceIsAbsent() {
        val selector = FaceIdentityTrackSelector(vector(4), minimumSimilarity = 0.8f)
        assertNull(selector.selectFrameFace(listOf(vector(9), vector(2))))
    }

    @Test
    fun doesNotSelectWhenTwoCandidatesAreAmbiguous() {
        val reference = vector(0)
        val near = FloatArray(512).also {
            it[0] = 0.999f
            it[1] = 0.0447f
        }
        val selector = FaceIdentityTrackSelector(
            reference, minimumSimilarity = 0.8f, minimumMargin = 0.05f
        )
        assertNull(selector.selectFrameFace(listOf(reference, near)))
    }
}
