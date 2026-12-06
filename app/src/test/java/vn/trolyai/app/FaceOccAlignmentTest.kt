package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import kotlin.math.sqrt

class FaceOccAlignmentTest {
    private val template = listOf(
        FaceOccAlignment.Point3(-1.0, 0.1, 0.2),
        FaceOccAlignment.Point3(1.0, 0.0, -0.1),
        FaceOccAlignment.Point3(0.0, 0.9, 0.3),
        FaceOccAlignment.Point3(-0.7, -0.8, 0.1),
        FaceOccAlignment.Point3(0.7, -0.7, -0.2)
    )

    @Test fun fitsPosAndMapsToCenteredFaceOccCrop() {
        val imageHeight = 480
        val source = template.map { point ->
            val x = 80.0 * point.x + 25.0 * point.y + 12.0 * point.z + 160.0
            val yBottom = -5.0 * point.x + 70.0 * point.y + 9.0 * point.z + 100.0
            FaceOccAlignment.Point2(x, imageHeight - 1.0 - yBottom)
        }

        val matrix = FaceOccAlignment.estimate(source, template, imageHeight)
        val fittedScale = (sqrt(80.0 * 80 + 25.0 * 25 + 12.0 * 12) +
            sqrt(5.0 * 5 + 70.0 * 70 + 9.0 * 9)) / 2.0
        val expectedScale = 116.0 / fittedScale
        assertEquals(expectedScale, matrix.m00, 1e-8)
        assertEquals(0.0, matrix.m01, 0.0)
        assertEquals(0.0, matrix.m10, 0.0)
        assertEquals(expectedScale, matrix.m11, 1e-8)
        assertEquals(128.0 - 160.0 * expectedScale, matrix.m02, 1e-7)
        assertEquals(128.0 - (imageHeight - 100.0) * expectedScale, matrix.m12, 1e-7)
    }

    @Test fun rejectsWrongLandmarkCount() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccAlignment.estimate(emptyList(), template, 480)
        }
    }

    @Test fun rejectsRankDeficientThreeDimensionalTemplate() {
        val collapsed = List(5) { FaceOccAlignment.Point3(1.0, 1.0, 1.0) }
        val source = List(5) { FaceOccAlignment.Point2(10.0 + it, 20.0 + it) }
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccAlignment.estimate(source, collapsed, 480)
        }
    }

    @Test fun rejectsNonFiniteLandmarks() {
        val source = template.map {
            FaceOccAlignment.Point2(it.x * 40.0, it.y * 40.0)
        }.toMutableList()
        source[2] = FaceOccAlignment.Point2(Double.NaN, 10.0)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccAlignment.estimate(source, template, 480)
        }
    }
    @Test fun reducesCanonical68PointTemplateInUpstreamOrder() {
        val points = List(68) { index ->
            FaceOccAlignment.Point3(index.toDouble(), (index * 2).toDouble(), (-index).toDouble())
        }
        val reduced = FaceOccAlignment.reduceMeanFace68(points)
        assertEquals(37.5, reduced[0].x, 0.0)
        assertEquals(75.0, reduced[0].y, 0.0)
        assertEquals(-37.5, reduced[0].z, 0.0)
        assertEquals(43.5, reduced[1].x, 0.0)
        assertEquals(87.0, reduced[1].y, 0.0)
        assertEquals(-43.5, reduced[1].z, 0.0)
        assertEquals(points[30], reduced[2])
        assertEquals(points[48], reduced[3])
        assertEquals(points[54], reduced[4])
    }

    @Test fun rejectsInvalid68PointTemplate() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccAlignment.reduceMeanFace68(List(67) { FaceOccAlignment.Point3(0.0, 0.0, 0.0) })
        }
        val invalid = List(68) { FaceOccAlignment.Point3(0.0, 0.0, 0.0) }.toMutableList()
        invalid[36] = FaceOccAlignment.Point3(Double.NaN, 0.0, 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccAlignment.reduceMeanFace68(invalid)
        }
    }

    @Test fun bundledCanonicalTemplateMatchesPinnedFaceOccMatValues() {
        val canonical = FaceOccCanonicalTemplate.meanFace5
        assertEquals(5, canonical.size)
        assertEquals(-0.31148657202720642, canonical[0].x, 0.0)
        assertEquals(0.29036077857017517, canonical[0].y, 0.0)
        assertEquals(0.55244243144989014, canonical[2].z, 0.0)
        assertEquals(-0.25216928124427795, canonical[3].x, 0.0)
        assertEquals(0.24846619367599487, canonical[4].x, 0.0)
    }

    @Test fun canonicalTemplateCanDriveFaceOccPosAlignment() {
        val canonical = FaceOccCanonicalTemplate.meanFace5
        val height = 720
        val source = canonical.map {
            FaceOccAlignment.Point2(210.0 + it.x * 180.0, height - 1.0 - (360.0 + it.y * 180.0))
        }
        val matrix = FaceOccAlignment.estimate(source, canonical, height)
        assertEquals(116.0 / 180.0, matrix.m00, 1e-6)
        assertEquals(0.0, matrix.m01, 0.0)
        assertEquals(0.0, matrix.m10, 0.0)
    }

}
