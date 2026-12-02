package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceAlignmentTest {
    @Test fun recoversTranslationAndScale() {
        val source = listOf(
            FaceAlignment.Point(0f, 0f), FaceAlignment.Point(10f, 0f),
            FaceAlignment.Point(5f, 5f), FaceAlignment.Point(2f, 10f),
            FaceAlignment.Point(8f, 10f)
        )
        val target = source.map { FaceAlignment.Point(it.x * 2f + 7f, it.y * 2f - 3f) }
        val matrix = FaceAlignment.estimateSimilarity(source, target)
        source.zip(target).forEach { (from, expected) ->
            val actual = matrix.map(from)
            assertEquals(expected.x, actual.x, 1e-4f)
            assertEquals(expected.y, actual.y, 1e-4f)
        }
    }

    @Test fun recoversRotationAndTranslation() {
        val source = listOf(
            FaceAlignment.Point(0f, 0f), FaceAlignment.Point(10f, 0f),
            FaceAlignment.Point(5f, 5f), FaceAlignment.Point(2f, 10f),
            FaceAlignment.Point(8f, 10f)
        )
        // 90-degree rotation followed by translation: (x,y)->(-y+20,x+4)
        val target = source.map { FaceAlignment.Point(-it.y + 20f, it.x + 4f) }
        val matrix = FaceAlignment.estimateSimilarity(source, target)
        source.zip(target).forEach { (from, expected) ->
            val actual = matrix.map(from)
            assertEquals(expected.x, actual.x, 1e-4f)
            assertEquals(expected.y, actual.y, 1e-4f)
        }
    }

    @Test fun rejectsDegenerateLandmarks() {
        val same = List(5) { FaceAlignment.Point(1f, 1f) }
        assertThrows(IllegalArgumentException::class.java) {
            FaceAlignment.estimateSimilarity(same, FaceAlignment.arcFace112Template())
        }
    }

    @Test fun arcFaceTemplatesHaveExpectedDimensions() {
        val template = FaceAlignment.arcFace128Template(256, 256)
        assertEquals(5, template.size)
        assertEquals(92.5892f, template[0].x, 1e-3f)
        assertEquals(103.3926f, FaceAlignment.arcFace112Template()[0].y, 1e-3f)
    }
}
