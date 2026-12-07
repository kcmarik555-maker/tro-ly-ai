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

    @Test
    fun multiFrameCrossingKeepsBothIdentitiesAcrossDetectorOrderChanges() {
        var trackA = floatArrayOf(0f, 0f, 50f, 50f)
        var trackB = floatArrayOf(120f, 0f, 170f, 50f)
        var velocityAX = 0f
        var velocityBX = 0f

        // Each row is the ArcFace similarity for [track A, track B] in
        // detector order. The detector deliberately reverses its ordering.
        val frames = listOf(
            listOf(
                floatArrayOf(80f, 0f, 130f, 50f), // B
                floatArrayOf(40f, 0f, 90f, 50f)   // A
            ),
            listOf(
                floatArrayOf(80f, 0f, 130f, 50f), // A, detector order reversed
                floatArrayOf(40f, 0f, 90f, 50f)   // B
            ),
            listOf(
                floatArrayOf(0f, 0f, 50f, 50f),   // B
                floatArrayOf(120f, 0f, 170f, 50f) // A
            )
        )
        val similarities = listOf(
            listOf(0.08f, 0.92f),
            listOf(0.92f, 0.08f),
            listOf(0.06f, 0.93f)
        )

        frames.forEachIndexed { frameIndex, detections ->
            val predictedA = FaceTrackMotion.predictBox(trackA, velocityAX, 0f, 1)
            val predictedB = FaceTrackMotion.predictBox(trackB, velocityBX, 0f, 1)
            val scoresA = FaceTrackScoring.scoreCandidates(
                predictedA, detections, similarities[frameIndex],
                minimumSimilarity = 0.18f, minimumMargin = 0.05f
            )
            val scoresB = FaceTrackScoring.scoreCandidates(
                predictedB, detections,
                similarities[frameIndex].map { 1f - it },
                minimumSimilarity = 0.18f, minimumMargin = 0.05f
            )
            val assignment = FaceTrackAssignment.solve(listOf(scoresA, scoresB))

            // A is always the second detection in frame 0, then the first
            // detection in the following frames. B must take the other one.
            val expectedA = if (frameIndex == 1) 0 else 1
            assertArrayEquals(intArrayOf(expectedA, 1 - expectedA), assignment)

            val nextA = detections[assignment[0]]
            val nextB = detections[assignment[1]]
            val nextVelocityA = FaceTrackMotion.updateVelocity(
                trackA, nextA, 1, velocityAX, 0f
            )
            val nextVelocityB = FaceTrackMotion.updateVelocity(
                trackB, nextB, 1, velocityBX, 0f
            )
            velocityAX = nextVelocityA.first
            velocityBX = nextVelocityB.first
            trackA = nextA.copyOf()
            trackB = nextB.copyOf()
        }
    }


    @Test
    fun reacquiresSameIdentityAfterOcclusionAndChangedFacePose() {
        val beforeOcclusion = floatArrayOf(0f, 0f, 50f, 50f)
        val lastVisible = floatArrayOf(10f, 0f, 60f, 50f)
        val velocity = FaceTrackMotion.updateVelocity(
            beforeOcclusion, lastVisible, 1, 0f, 0f
        )

        // No detection during two occluded frames: do not force an assignment.
        val missing = FaceTrackAssignment.solve(listOf(emptyList()))
        assertArrayEquals(intArrayOf(-1), missing)

        val predicted = FaceTrackMotion.predictBox(
            lastVisible, velocity.first, velocity.second, 2
        )
        val samePersonAfterTurning = floatArrayOf(20f, 0f, 70f, 50f)
        val neighboringPerson = floatArrayOf(22f, 0f, 72f, 50f)

        // A pose change lowers identity similarity, but the same person still
        // clears the conservative identity gate. Similar geometry alone must
        // not let a neighboring person take over the track.
        val scores = FaceTrackScoring.scoreCandidates(
            predicted,
            listOf(neighboringPerson, samePersonAfterTurning),
            listOf(0.12f, 0.34f),
            minimumSimilarity = 0.18f,
            minimumMargin = 0.05f
        )
        assertNull(scores[0])
        assertNotNull(scores[1])
        assertArrayEquals(intArrayOf(1), FaceTrackAssignment.solve(listOf(scores)))
    }

}
