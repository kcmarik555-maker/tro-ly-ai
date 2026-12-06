package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * Regression coverage for two selected people crossing while SCRFD returns
 * detections in the opposite order. Identity similarity must dominate the
 * misleading box-overlap geometry, and each detection may be assigned once.
 */
class FaceTrackCrossingTest {
    @Test
    fun crossingFacesKeepTheirTrackIdsWhenDetectionOrderReverses() {
        val trackA = floatArrayOf(0f, 0f, 100f, 100f)
        val trackB = floatArrayOf(80f, 0f, 180f, 100f)

        // The people have crossed. SCRFD returns person B before person A.
        val detectionB = floatArrayOf(10f, 0f, 110f, 100f)
        val detectionA = floatArrayOf(70f, 0f, 170f, 100f)

        val similarity = listOf(
            listOf(0.05f, 0.90f), // Track A: only detection A is identity-valid.
            listOf(0.90f, 0.05f)  // Track B: only detection B is identity-valid.
        )
        val boxes = listOf(detectionB, detectionA)
        val scores = listOf(trackA, trackB).mapIndexed { trackIndex, trackBox ->
            FaceTrackScoring.scoreCandidates(
                trackBox,
                boxes,
                similarity[trackIndex],
                minimumSimilarity = 0.18f,
                minimumMargin = 0.05f
            )
        }

        assertNull(scores[0][0])
        assertNotNull(scores[0][1])
        assertNotNull(scores[1][0])
        assertNull(scores[1][1])
        assertArrayEquals(intArrayOf(1, 0), FaceTrackAssignment.solve(scores))
    }

    @Test
    fun overlappingCrossingGeometryCannotOverrideIdentityGate() {
        val original = floatArrayOf(0f, 0f, 100f, 100f)
        val neighboringPerson = floatArrayOf(5f, 0f, 105f, 100f)

        // Even almost-perfect overlap must not cause a silent identity switch.
        assertNull(FaceTrackScoring.score(original, neighboringPerson, 0.12f))
    }

    @Test
    fun distantLookalikeDoesNotBlockCrossingTrackReacquisition() {
        val predicted = floatArrayOf(0f, 0f, 100f, 100f)
        val plausible = floatArrayOf(8f, 0f, 108f, 100f)
        val distantLookalike = floatArrayOf(500f, 500f, 600f, 600f)
        val scores = FaceTrackScoring.scoreCandidates(
            predicted,
            listOf(plausible, distantLookalike),
            listOf(0.47f, 0.46f),
            minimumSimilarity = 0.18f,
            minimumMargin = 0.05f
        )
        assertNotNull(scores[0])
        assertNull(scores[1])
        assertArrayEquals(intArrayOf(0), FaceTrackAssignment.solve(listOf(scores)))
    }
}
