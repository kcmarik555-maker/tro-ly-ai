package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class FaceTrackAssignmentTest {
    @Test
    fun globalAssignmentBeatsGreedyChoice() {
        val result = FaceTrackAssignment.solve(
            listOf(
                listOf(0.90f, 0.80f),
                listOf(0.85f, null)
            )
        )
        assertArrayEquals(intArrayOf(1, 0), result)
    }

    @Test
    fun leavesTrackUnmatchedWhenNoValidDetectionExists() {
        val result = FaceTrackAssignment.solve(
            listOf(
                listOf(null, Float.NaN),
                listOf(0.7f, null)
            )
        )
        assertArrayEquals(intArrayOf(-1, 0), result)
    }

    @Test
    fun supportsMoreDetectionsThanTracksAndDoesNotReuseDetection() {
        val result = FaceTrackAssignment.solve(
            listOf(
                listOf(0.4f, 0.9f, 0.1f),
                listOf(0.8f, 0.2f, 0.7f)
            )
        )
        assertArrayEquals(intArrayOf(1, 0), result)
        assertEquals(2, result.distinct().size)
    }

    @Test
    fun leavesEveryTrackUnmatchedWhenThereAreNoDetections() {
        assertArrayEquals(
            intArrayOf(-1, -1, -1),
            FaceTrackAssignment.solve(listOf(emptyList(), emptyList(), emptyList()))
        )
    }

    @Test
    fun emptyTrackListReturnsEmptyAssignment() {
        assertArrayEquals(intArrayOf(), FaceTrackAssignment.solve(emptyList()))
    }

    @Test
    fun zeroNegativeAndInfiniteScoresNeverBecomeAssignments() {
        val result = FaceTrackAssignment.solve(
            listOf(
                listOf(0f, -0.2f, Float.POSITIVE_INFINITY),
                listOf(Float.NEGATIVE_INFINITY, null, Float.NaN)
            )
        )
        assertArrayEquals(intArrayOf(-1, -1), result)
    }

    @Test
    fun rectangularMatrixWithNoTracksAndDetectionsIsHandled() {
        assertArrayEquals(intArrayOf(), FaceTrackAssignment.solve(emptyList()))
    }
}
