package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccMaskWarperTest {
    @Test fun identityTransformPreservesMaskExactly() {
        val source = byteArrayOf(0, 1, 2, 3, 4, 5)
        val identity = FaceOccAlignment.Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        assertArrayEquals(source, FaceOccMaskWarper.warpNearest(3, 2, source, identity, 3))
    }

    @Test fun nearestSamplingUsesPillowHalfUpPixelSelection() {
        val source = byteArrayOf(10, 20, 30, 40)
        val halfPixelShift = FaceOccAlignment.Matrix2x3(
            1.0, 0.0, -0.5, 0.0, 1.0, 0.0
        )
        val result = FaceOccMaskWarper.warpNearest(4, 1, source, halfPixelShift, 4)
        assertArrayEquals(byteArrayOf(20, 30, 40, 0), result)
    }

    @Test fun outOfBoundsSamplesAreZeroFilled() {
        val source = byteArrayOf(7, 8, 9, 10)
        val shifted = FaceOccAlignment.Matrix2x3(
            1.0, 0.0, 2.0, 0.0, 1.0, 0.0
        )
        val result = FaceOccMaskWarper.warpNearest(4, 1, source, shifted, 4)
        assertArrayEquals(byteArrayOf(0, 0, 7, 8), result)
    }

    @Test fun rejectsMalformedMaskAndUnsupportedTransform() {
        val identity = FaceOccAlignment.Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskWarper.warpNearest(2, 2, byteArrayOf(1), identity, 2)
        }
        val shear = FaceOccAlignment.Matrix2x3(1.0, 0.1, 0.0, 0.0, 1.0, 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccMaskWarper.warpNearest(2, 2, ByteArray(4), shear, 2)
        }
    }
}
