package vn.trolyai.app

import org.junit.Assert.assertNull
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceTrackScoringTest {
    private val sameBox = floatArrayOf(10f, 10f, 110f, 110f)


    @Test
    fun ambiguousIdentityCandidatesAreRejected() {
        assertTrue(
            FaceTrackScoring.hasAmbiguousIdentityCandidates(
                listOf(0.82f, 0.79f, 0.21f), minimumSimilarity = 0.18f, minimumMargin = 0.05f
            )
        )
    }

    @Test
    fun clearlySeparatedIdentityCandidateIsNotAmbiguous() {
        assertTrue(
            !FaceTrackScoring.hasAmbiguousIdentityCandidates(
                listOf(0.91f, 0.72f, 0.21f), minimumSimilarity = 0.18f, minimumMargin = 0.05f
            )
        )
    }

    @Test
    fun weakCandidatesDoNotCreateFalseAmbiguity() {
        assertTrue(
            !FaceTrackScoring.hasAmbiguousIdentityCandidates(
                listOf(0.17f, 0.16f, 0.10f),
                minimumSimilarity = 0.18f,
                minimumMargin = 0.05f
            )
        )
    }

    @Test
    fun oneIdentityCandidateCannotBeAmbiguous() {
        assertTrue(
            !FaceTrackScoring.hasAmbiguousIdentityCandidates(
                listOf(0.91f), minimumSimilarity = 0.18f, minimumMargin = 0.05f
            )
        )
    }

    @Test
    fun lowIdentitySimilarityCannotBeOverriddenByPerfectOverlap() {
        assertNull(FaceTrackScoring.score(sameBox, sameBox, 0.10f))
    }

    @Test
    fun distantCandidateNeedsStrongIdentityEvidence() {
        val distant = floatArrayOf(400f, 400f, 500f, 500f)
        assertNull(FaceTrackScoring.score(sameBox, distant, 0.30f))
        assertNotNull(FaceTrackScoring.score(sameBox, distant, 0.60f))
    }

    @Test
    fun plausibleSameIdentityGetsPositiveScore() {
        val nearby = floatArrayOf(15f, 12f, 115f, 112f)
        val score = FaceTrackScoring.score(sameBox, nearby, 0.75f)
        assertNotNull(score)
        assertTrue(score!! > 0f)
    }

    @Test
    fun malformedBoxesAreRejected() {
        assertNull(FaceTrackScoring.score(sameBox, floatArrayOf(5f, 5f, 5f, 9f), 0.9f))
    }

    @Test
    fun rejectsCosineSimilarityOutsideItsMathematicalRange() {
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            FaceTrackScoring.score(sameBox, sameBox, 1.01f)
        }
        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            FaceTrackScoring.score(sameBox, sameBox, -1.01f)
        }
    }

    @Test
    fun acceptsExactCosineSimilarityBoundsWithoutProducingInvalidScore() {
        val identical = FaceTrackScoring.score(sameBox, sameBox, 1f)
        val opposite = FaceTrackScoring.score(sameBox, sameBox, -1f)
        assertNotNull(identical)
        assertTrue(identical!! in 0f..1f)
        assertNull(opposite)
    }
}
