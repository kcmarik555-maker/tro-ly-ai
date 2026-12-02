package vn.trolyai.app

import org.junit.Assert.*
import org.junit.Test

class FaceTrackAssociatorTest {
    private fun face(x: Float, y: Float = 20f, size: Float = 40f) =
        ScrfdDecoder.Detection(
            floatArrayOf(x, y, x + size, y + size),
            0.95f,
            listOf(
                ScrfdDecoder.Point(x + 10f, y + 12f),
                ScrfdDecoder.Point(x + 30f, y + 12f),
                ScrfdDecoder.Point(x + 20f, y + 22f),
                ScrfdDecoder.Point(x + 12f, y + 32f),
                ScrfdDecoder.Point(x + 28f, y + 32f)
            )
        )

    @Test fun keepsTrackIdWhenFaceMovesSlightlyBetweenFrames() {
        val tracker = FaceTrackAssociator()
        val first = tracker.update(listOf(face(20f)))
        val second = tracker.update(listOf(face(28f)))
        assertEquals(first.single().id, second.single().id)
        assertEquals(28f, second.single().box[0])
    }

    @Test fun maintainsSeparateTracksForTwoFaces() {
        val tracker = FaceTrackAssociator()
        val first = tracker.update(listOf(face(20f), face(160f)))
        val second = tracker.update(listOf(face(166f), face(25f)))
        assertEquals(2, second.size)
        val left = second.minBy { it.box[0] }
        val right = second.maxBy { it.box[0] }
        assertEquals(first.minBy { it.box[0] }.id, left.id)
        assertEquals(first.maxBy { it.box[0] }.id, right.id)
    }

    @Test fun temporarilyMissingFaceKeepsTrackDuringConfiguredGracePeriod() {
        val tracker = FaceTrackAssociator(maxMissedFrames = 2)
        val id = tracker.update(listOf(face(20f))).single().id
        assertEquals(1, tracker.update(emptyList()).single().missedFrames)
        assertEquals(id, tracker.update(listOf(face(23f))).single().id)
    }

    @Test fun resetStartsFreshTrackIds() {
        val tracker = FaceTrackAssociator()
        tracker.update(listOf(face(20f)))
        tracker.reset()
        assertEquals(1, tracker.update(listOf(face(20f))).single().id)
    }
}
