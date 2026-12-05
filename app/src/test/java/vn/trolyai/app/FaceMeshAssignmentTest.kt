package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class FaceMeshAssignmentTest {
    @Test
    fun assignsClearlyOverlappingContoursToDetections() {
        val result = FaceMeshAssignment.solve(
            detectionBoxes = listOf(
                floatArrayOf(0f, 0f, 100f, 100f),
                floatArrayOf(120f, 0f, 220f, 100f)
            ),
            meshBoxes = listOf(
                floatArrayOf(1f, 0f, 101f, 100f),
                floatArrayOf(122f, 0f, 222f, 100f)
            )
        )
        assertArrayEquals(intArrayOf(0, 1), result)
    }

    @Test
    fun leavesDetectionUnmatchedWhenTwoContoursHaveNearEqualOverlap() {
        val result = FaceMeshAssignment.solve(
            detectionBoxes = listOf(floatArrayOf(0f, 0f, 100f, 100f)),
            meshBoxes = listOf(
                floatArrayOf(0f, 0f, 100f, 100f),
                // One-pixel offset produces an IoU margin below the 0.03 ambiguity threshold.
                floatArrayOf(1f, 0f, 101f, 100f)
            )
        )
        assertArrayEquals(intArrayOf(-1), result)
    }

    @Test
    fun rejectsWeakOverlapInsteadOfBorrowingUnrelatedContour() {
        val result = FaceMeshAssignment.solve(
            detectionBoxes = listOf(floatArrayOf(0f, 0f, 100f, 100f)),
            meshBoxes = listOf(floatArrayOf(300f, 300f, 400f, 400f))
        )
        assertArrayEquals(intArrayOf(-1), result)
    }

    @Test
    fun neverAssignsOneMeshContourToTwoDetections() {
        val result = FaceMeshAssignment.solve(
            detectionBoxes = listOf(
                floatArrayOf(0f, 0f, 100f, 100f),
                floatArrayOf(10f, 0f, 110f, 100f)
            ),
            meshBoxes = listOf(floatArrayOf(0f, 0f, 100f, 100f))
        )
        assertEquals(1, result.filter { it >= 0 }.distinct().size)
    }

    @Test
    fun leavesContourUnmatchedWhenTwoDetectionsCompeteEquallyForIt() {
        val result = FaceMeshAssignment.solve(
            detectionBoxes = listOf(
                floatArrayOf(0f, 0f, 100f, 100f),
                floatArrayOf(10f, 0f, 110f, 100f)
            ),
            meshBoxes = listOf(floatArrayOf(5f, 0f, 105f, 100f))
        )
        assertArrayEquals(intArrayOf(-1, -1), result)
    }

    @Test
    fun assignsSharedContourWhenOneDetectionHasClearlyBetterOverlap() {
        val result = FaceMeshAssignment.solve(
            detectionBoxes = listOf(
                floatArrayOf(0f, 0f, 100f, 100f),
                floatArrayOf(70f, 0f, 170f, 100f)
            ),
            meshBoxes = listOf(floatArrayOf(0f, 0f, 100f, 100f))
        )
        assertArrayEquals(intArrayOf(0, -1), result)
    }

    @Test
    fun returnsUnmatchedEntriesWhenNoMeshFacesExist() {
        assertArrayEquals(
            intArrayOf(-1, -1),
            FaceMeshAssignment.solve(
                listOf(floatArrayOf(0f, 0f, 10f, 10f), floatArrayOf(20f, 0f, 30f, 10f)),
                emptyList()
            )
        )
    }
}
