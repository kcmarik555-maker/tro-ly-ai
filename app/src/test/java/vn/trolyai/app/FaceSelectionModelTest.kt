package vn.trolyai.app

import org.junit.Assert.*
import org.junit.Test

class FaceSelectionModelTest {
    private fun detection(left: Float, top: Float, score: Float = 0.9f) =
        ScrfdDecoder.Detection(
            floatArrayOf(left, top, left + 40f, top + 50f),
            score,
            listOf(
                ScrfdDecoder.Point(left + 10f, top + 15f),
                ScrfdDecoder.Point(left + 30f, top + 15f),
                ScrfdDecoder.Point(left + 20f, top + 25f),
                ScrfdDecoder.Point(left + 12f, top + 38f),
                ScrfdDecoder.Point(left + 28f, top + 38f)
            )
        )

    @Test fun assignsReadableIdsInTopToBottomThenLeftToRightOrder() {
        val model = FaceSelectionModel()
        val result = model.update(listOf(
            detection(200f, 100f),
            detection(20f, 20f),
            detection(120f, 20f)
        ))
        assertEquals(listOf(1, 2, 3), result.faces.map { it.id })
        assertEquals(20f, result.faces[0].box[0])
        assertEquals(120f, result.faces[1].box[0])
        assertEquals(200f, result.faces[2].box[0])
    }

    @Test fun onlyExplicitlySelectedFaceBecomesTarget() {
        val model = FaceSelectionModel()
        model.update(listOf(detection(10f, 10f), detection(100f, 10f)))
        val selected = model.select(2)
        assertEquals(2, selected.selectedId)
        assertEquals(100f, selected.selected!!.box[0])
    }

    @Test fun newDetectionSnapshotClearsOldSelection() {
        val model = FaceSelectionModel()
        model.update(listOf(detection(10f, 10f)))
        model.select(1)
        val refreshed = model.update(listOf(detection(10f, 10f), detection(100f, 10f)))
        assertNull(refreshed.selectedId)
    }

    @Test fun rejectsUnknownFaceId() {
        val model = FaceSelectionModel()
        model.update(listOf(detection(10f, 10f)))
        try {
            model.select(9)
            fail("Expected invalid face id to be rejected")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test fun clearSelectionKeepsDetectedFaces() {
        val model = FaceSelectionModel()
        model.update(listOf(detection(10f, 10f)))
        model.select(1)
        val cleared = model.clearSelection()
        assertEquals(1, cleared.faces.size)
        assertNull(cleared.selectedId)
    }
}
