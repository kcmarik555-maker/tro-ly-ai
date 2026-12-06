package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class FaceMeshMaskAlphaTest {
    private val ovalIndices = intArrayOf(
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    )

    private fun ellipseLandmarks(): List<FaceLandmarkAnalyzer.Point> {
        val points = MutableList(478) { FaceLandmarkAnalyzer.Point(0.5f, 0.5f, 0f) }
        ovalIndices.forEachIndexed { index, landmarkIndex ->
            val angle = 2.0 * PI * index / ovalIndices.size
            points[landmarkIndex] = FaceLandmarkAnalyzer.Point(
                (128.0 + 60.0 * cos(angle)) .toFloat() / 256f,
                (128.0 + 75.0 * sin(angle)) .toFloat() / 256f,
                0f
            )
        }
        return points
    }

    private fun mask(): ByteArray = FaceMeshMaskAlpha.create(
        landmarks = ellipseLandmarks(),
        imageWidth = 256,
        imageHeight = 256,
        frameToCrop = FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f),
        featherWidth = 18f
    )

    @Test fun rotatedFaceContourStillProducesAnOpaqueInterior() {
        val angle = 35.0 * PI / 180.0
        val c = cos(angle)
        val s = sin(angle)
        val points = ellipseLandmarks().toMutableList()
        ovalIndices.forEach { index ->
            val point = points[index]
            val x = point.x * 256f - 128f
            val y = point.y * 256f - 128f
            points[index] = FaceLandmarkAnalyzer.Point(
                ((x * c - y * s + 128.0) / 256.0).toFloat(),
                ((x * s + y * c + 128.0) / 256.0).toFloat(),
                point.z
            )
        }
        val result = FaceMeshMaskAlpha.create(
            points, 256, 256,
            FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        )
        assertEquals(255, result[128 * 256 + 128].toInt() and 0xff)
    }

    @Test fun centerIsOpaqueAndOutsideIsTransparent() {
        val result = mask()
        assertEquals(255, result[128 * 256 + 128].toInt() and 0xff)
        assertEquals(0, result[0].toInt() and 0xff)
    }

    @Test fun edgeHasSmoothFeatherTransition() {
        val result = mask()
        val inner = result[128 * 256 + 180].toInt() and 0xff
        val edge = result[128 * 256 + 188].toInt() and 0xff
        val outer = result[128 * 256 + 198].toInt() and 0xff
        assertTrue(inner > edge)
        assertTrue(edge > outer)
        assertTrue(edge in 1..254)
        assertEquals(0, outer)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsCollapsedFaceContour() {
        val points = ellipseLandmarks().toMutableList()
        ovalIndices.forEach { index ->
            points[index] = FaceLandmarkAnalyzer.Point(0.5f, 0.5f, 0f)
        }
        FaceMeshMaskAlpha.create(
            points, 256, 256,
            FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        )
    }


    @Test(expected = IllegalArgumentException::class)
    fun rejectsSelfCrossingFaceContour() {
        val points = ellipseLandmarks().toMutableList()
        // Reverse a contiguous arc so the polygon folds back through itself.
        val indices = ovalIndices.toList()
        val reversed = indices.subList(5, 18).reversed()
        reversed.forEachIndexed { offset, landmarkIndex ->
            val angle = 2.0 * PI * offset / reversed.size
            points[landmarkIndex] = FaceLandmarkAnalyzer.Point(
                (128.0 + 60.0 * cos(angle)).toFloat() / 256f,
                (128.0 + 75.0 * sin(angle)).toFloat() / 256f,
                0f
            )
        }
        FaceMeshMaskAlpha.create(
            points, 256, 256,
            FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonAdjacentContourEdgesTouchingAtSamePoint() {
        val points = ellipseLandmarks().toMutableList()
        val first = ovalIndices[0]
        val nonAdjacent = ovalIndices[12]
        points[nonAdjacent] = points[first]
        FaceMeshMaskAlpha.create(
            points, 256, 256,
            FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        )
    }


    @Test
    fun rejectsCollinearOverlappingNonAdjacentEdges() {
        val a = FaceAlignment.Point(0f, 0f)
        val b = FaceAlignment.Point(4f, 0f)
        val c = FaceAlignment.Point(2f, 0f)
        val d = FaceAlignment.Point(6f, 0f)
        assertTrue(FaceMeshMaskAlpha.segmentsIntersect(a, b, c, d))
    }

    @Test
    fun acceptsDisjointCollinearEdges() {
        val a = FaceAlignment.Point(0f, 0f)
        val b = FaceAlignment.Point(2f, 0f)
        val c = FaceAlignment.Point(3f, 0f)
        val d = FaceAlignment.Point(5f, 0f)
        assertTrue(!FaceMeshMaskAlpha.segmentsIntersect(a, b, c, d))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsIncompleteMesh() {
        FaceMeshMaskAlpha.create(
            landmarks = emptyList(),
            imageWidth = 256,
            imageHeight = 256,
            frameToCrop = FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        )
    }

    @Test
    fun ignoresNonFiniteLandmarksOutsideTheFaceOvalContour() {
        val points = ellipseLandmarks().toMutableList()
        points[468] = FaceLandmarkAnalyzer.Point(Float.NaN, Float.POSITIVE_INFINITY, Float.NaN)
        val result = FaceMeshMaskAlpha.create(
            points, 256, 256,
            FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        )
        assertEquals(255, result[128 * 256 + 128].toInt() and 0xff)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFiniteLandmarks() {
        val points = ellipseLandmarks().toMutableList()
        points[10] = FaceLandmarkAnalyzer.Point(Float.NaN, 0.5f, 0f)
        FaceMeshMaskAlpha.create(
            points, 256, 256,
            FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        )
    }
}
