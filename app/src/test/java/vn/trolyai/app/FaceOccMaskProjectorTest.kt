package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccMaskProjectorTest {
    private val identityFaceOcc = FaceOccAlignment.Matrix2x3(
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0
    )

    @Test fun identicalFrameTransformsPreserveMask() {
        val source = ByteArray(9) { (it + 1).toByte() }
        val identityAlpha = FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        assertArrayEquals(source, FaceOccMaskProjector.projectToAlphaCrop(
            3, 3, source, identityFaceOcc, identityAlpha, 3
        ))
    }

    @Test fun mapsRotatedAlphaFaceCropBackIntoFaceOccCoordinates() {
        val source = ByteArray(9) { (it + 1).toByte() }
        val rotatedAlpha = FaceAlignment.Matrix2x3(0f, -1f, 2f, 1f, 0f, 0f)
        val expected = byteArrayOf(7, 4, 1, 8, 5, 2, 9, 6, 3)
        assertArrayEquals(expected, FaceOccMaskProjector.projectToAlphaCrop(
            3, 3, source, identityFaceOcc, rotatedAlpha, 3
        ))
    }

    @Test fun zeroFillsPixelsOutsideFaceOccCrop() {
        val source = ByteArray(9) { (it + 1).toByte() }
        val shiftedAlpha = FaceAlignment.Matrix2x3(1f, 0f, 1f, 0f, 1f, 0f)
        val expected = byteArrayOf(0, 1, 2, 0, 4, 5, 0, 7, 8)
        assertArrayEquals(expected, FaceOccMaskProjector.projectToAlphaCrop(
            3, 3, source, identityFaceOcc, shiftedAlpha, 3
        ))
    }

    @Test fun projectsRawLogitsWithoutChangingTheirValues() {
        val source = FloatArray(9) { it - 4f }
        val identityAlpha = FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        assertArrayEquals(source, FaceOccMaskProjector.projectLogitsToAlphaCrop(
            3, 3, source, identityFaceOcc, identityAlpha, 3
        ), 0f)
    }

    @Test fun projectsLogitsThroughRotationAndPreservesSign() {
        val source = floatArrayOf(-4f, -3f, -2f, -1f, 0f, 1f, 2f, 3f, 4f)
        val rotatedAlpha = FaceAlignment.Matrix2x3(0f, -1f, 2f, 1f, 0f, 0f)
        val expected = floatArrayOf(2f, -1f, -4f, 3f, 0f, -3f, 4f, 1f, -2f)
        assertArrayEquals(expected, FaceOccMaskProjector.projectLogitsToAlphaCrop(
            3, 3, source, identityFaceOcc, rotatedAlpha, 3
        ), 0f)
    }

    @Test fun rejectsSingularTransformAndMalformedOrNonFiniteInput() {
        val singular = FaceAlignment.Matrix2x3(1f, 2f, 0f, 2f, 4f, 0f)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskProjector.projectToAlphaCrop(
                3, 3, ByteArray(9), identityFaceOcc, singular, 3
            )
        }
        val identityAlpha = FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskProjector.projectToAlphaCrop(
                3, 3, ByteArray(8), identityFaceOcc, identityAlpha, 3
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskProjector.projectLogitsToAlphaCrop(
                3, 3, FloatArray(9) { if (it == 4) Float.NaN else 1f },
                identityFaceOcc, identityAlpha, 3
            )
        }
    }
}
