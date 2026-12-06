package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccMaskProjectorTest {
    private val identityFaceOcc = FaceOccAlignment.Matrix2x3(
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0
    )

    @Test fun identicalFrameTransformsPreserveMask() {
        val source = ByteArray(9) { (it + 1).toByte() }
        val identityAlpha = FaceAlignment.Matrix2x3(
            1f, 0f, 0f, 0f, 1f, 0f
        )
        assertArrayEquals(
            source,
            FaceOccMaskProjector.projectToAlphaCrop(
                3, 3, source, identityFaceOcc, identityAlpha, 3
            )
        )
    }

    @Test fun mapsRotatedAlphaFaceCropBackIntoFaceOccCoordinates() {
        val source = ByteArray(9) { (it + 1).toByte() }
        // Frame -> AlphaFace crop: a clockwise quarter-turn around a 3x3 grid.
        val rotatedAlpha = FaceAlignment.Matrix2x3(
            0f, -1f, 2f, 1f, 0f, 0f
        )
        val expected = byteArrayOf(
            7, 4, 1,
            8, 5, 2,
            9, 6, 3
        )
        assertArrayEquals(
            expected,
            FaceOccMaskProjector.projectToAlphaCrop(
                3, 3, source, identityFaceOcc, rotatedAlpha, 3
            )
        )
    }

    @Test fun zeroFillsPixelsOutsideFaceOccCrop() {
        val source = ByteArray(9) { (it + 1).toByte() }
        val shiftedAlpha = FaceAlignment.Matrix2x3(
            1f, 0f, 1f, 0f, 1f, 0f
        )
        val expected = byteArrayOf(
            0, 1, 2,
            0, 4, 5,
            0, 7, 8
        )
        assertArrayEquals(
            expected,
            FaceOccMaskProjector.projectToAlphaCrop(
                3, 3, source, identityFaceOcc, shiftedAlpha, 3
            )
        )
    }

    @Test fun rejectsSingularAlphaTransformAndMalformedMask() {
        val singular = FaceAlignment.Matrix2x3(
            1f, 2f, 0f, 2f, 4f, 0f
        )
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskProjector.projectToAlphaCrop(
                3, 3, ByteArray(9), identityFaceOcc, singular, 3
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskProjector.projectToAlphaCrop(
                3, 3, ByteArray(8), identityFaceOcc,
                FaceAlignment.Matrix2x3(1f, 0f, 0f, 0f, 1f, 0f), 3
            )
        }
    }
}
