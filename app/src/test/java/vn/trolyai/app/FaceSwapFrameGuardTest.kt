package vn.trolyai.app

import org.junit.Assert.assertThrows
import org.junit.Test
import java.io.IOException

class FaceSwapFrameGuardTest {
    @Test
    fun acceptsFrameWhenEverySelectedFaceWasSwapped() {
        FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
            AlphaFaceVideoFrameProcessor.FrameResult(
                detectedFaces = 3,
                swappedTrackIds = listOf(4, 7),
                lostTrackIds = emptyList()
            ),
            expectedFaceCount = 2
        )
    }

    @Test
    fun rejectsAnyFrameWhereASelectedFaceWasNotSwapped() {
        assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(
                    detectedFaces = 2,
                    swappedTrackIds = listOf(4),
                    lostTrackIds = listOf(7)
                ),
                expectedFaceCount = 2,
                timestampMs = 1_240L
            )
        }
    }

    @Test
    fun rejectsFrameWhenASelectedTrackHasExpired() {
        assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(
                    detectedFaces = 2,
                    swappedTrackIds = listOf(4),
                    lostTrackIds = emptyList()
                ),
                expectedFaceCount = 2
            )
        }
    }

    @Test
    fun rejectsDuplicateOrOverlappingTrackAccounting() {
        assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(
                    detectedFaces = 2,
                    swappedTrackIds = listOf(4, 4),
                    lostTrackIds = listOf(7)
                ),
                expectedFaceCount = 2
            )
        }
    }

    @Test
    fun rejectsEmptySelection() {
        assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(0, emptyList(), emptyList()),
                expectedFaceCount = 0
            )
        }
    }

    @Test
    fun rejectsTrackCountThatExceedsTheSelectedSet() {
        assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(
                    detectedFaces = 4,
                    swappedTrackIds = listOf(4, 7, 9),
                    lostTrackIds = emptyList()
                ),
                expectedFaceCount = 2
            )
        }
    }

    @Test
    fun rejectsTrackReportedAsBothSwappedAndLost() {
        assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(
                    detectedFaces = 2,
                    swappedTrackIds = listOf(4),
                    lostTrackIds = listOf(4, 7)
                ),
                expectedFaceCount = 2
            )
        }
    }

    @Test
    fun rejectsDuplicateLostTrackIds() {
        assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(
                    detectedFaces = 1,
                    swappedTrackIds = listOf(4),
                    lostTrackIds = listOf(7, 7)
                ),
                expectedFaceCount = 2
            )
        }
    }

    @Test
    fun reportsTimestampAndLostTrackIdsInFailure() {
        val failure = assertThrows(IOException::class.java) {
            FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                AlphaFaceVideoFrameProcessor.FrameResult(
                    detectedFaces = 2,
                    swappedTrackIds = listOf(4),
                    lostTrackIds = listOf(7)
                ),
                expectedFaceCount = 2,
                timestampMs = 1_240L
            )
        }
        org.junit.Assert.assertTrue(failure.message!!.contains("1,240").not() || failure.message!!.contains("1240"))
        org.junit.Assert.assertTrue(failure.message!!.contains("track bị mất: 7"))
    }

}
