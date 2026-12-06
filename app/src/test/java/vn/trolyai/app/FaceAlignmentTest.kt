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

    @Test fun robustFitRejectsOneDisplacedLandmark() {
        val source = listOf(
            FaceAlignment.Point(20f, 20f), FaceAlignment.Point(80f, 20f),
            FaceAlignment.Point(50f, 55f), FaceAlignment.Point(30f, 90f),
            FaceAlignment.Point(70f, 90f)
        )
        val expected = source.map {
            FaceAlignment.Point(it.x * 1.4f + 12f, it.y * 1.4f - 8f)
        }.toMutableList()
        // Simulate a badly localized mouth corner.
        expected[2] = FaceAlignment.Point(220f, 12f)

        val matrix = FaceAlignment.estimateSimilarityRobust(source, expected)
        for (index in listOf(0, 1, 3, 4)) {
            val actual = matrix.map(source[index])
            assertEquals(expected[index].x, actual.x, 1e-3f)
            assertEquals(expected[index].y, actual.y, 1e-3f)
        }
    }

    @Test fun rejectsModeratelyDisplacedLandmarkInsteadOfFittingAllFive() {
        val source = listOf(
            FaceAlignment.Point(20f, 20f), FaceAlignment.Point(80f, 20f),
            FaceAlignment.Point(50f, 55f), FaceAlignment.Point(30f, 90f),
            FaceAlignment.Point(70f, 90f)
        )
        val expected = source.map {
            FaceAlignment.Point(it.x * 1.4f + 12f, it.y * 1.4f - 8f)
        }.toMutableList()
        // A 55px crop-space displacement was previously hidden by the 100px
        // threshold, pulling the fitted alignment away from four good points.
        expected[2] = FaceAlignment.Point(expected[2].x + 55f, expected[2].y - 11f)

        val matrix = FaceAlignment.estimateSimilarityRobust(source, expected)
        for (index in listOf(0, 1, 3, 4)) {
            val actual = matrix.map(source[index])
            assertEquals(expected[index].x, actual.x, 1e-3f)
            assertEquals(expected[index].y, actual.y, 1e-3f)
        }
    }

    @Test fun defaultRansacThresholdKeepsOrdinaryLandmarkJitter() {
        val source = listOf(
            FaceAlignment.Point(20f, 20f), FaceAlignment.Point(80f, 20f),
            FaceAlignment.Point(50f, 55f), FaceAlignment.Point(30f, 90f),
            FaceAlignment.Point(70f, 90f)
        )
        val noisy = source.mapIndexed { index, point ->
            FaceAlignment.Point(
                point.x * 1.4f + 12f + if (index == 2) 8f else 0f,
                point.y * 1.4f - 8f
            )
        }
        val expected = FaceAlignment.estimateSimilarity(source, noisy)
        val actual = FaceAlignment.estimateSimilarityRobust(source, noisy)
        source.forEach { point ->
            val expectedPoint = expected.map(point)
            val actualPoint = actual.map(point)
            assertEquals(expectedPoint.x, actualPoint.x, 1e-3f)
            assertEquals(expectedPoint.y, actualPoint.y, 1e-3f)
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
        assertEquals(51.6963f, FaceAlignment.arcFace112Template()[0].y, 1e-3f)
    }
}