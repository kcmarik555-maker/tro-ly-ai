package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccMaskWarperTest {
    @Test fun identityTransformPreservesSquareMaskExactly() {
        val source = ByteArray(3 * 3) { it.toByte() }
        val identity = FaceOccAlignment.Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        assertArrayEquals(source, FaceOccMaskWarper.warpNearest(3, 3, source, identity, 3))
    }

    @Test fun nearestSamplingUsesPillowHalfUpPixelSelection() {
        val row = byteArrayOf(10, 20, 30, 40)
        val source = ByteArray(4 * 4) { row[it % 4] }
        val halfPixelShift = FaceOccAlignment.Matrix2x3(
            1.0, 0.0, -0.5, 0.0, 1.0, 0.0
        )
        val expectedRow = byteArrayOf(20, 30, 40, 0)
        val expected = ByteArray(4 * 4) { expectedRow[it % 4] }
        assertArrayEquals(expected, FaceOccMaskWarper.warpNearest(4, 4, source, halfPixelShift, 4))
    }

    @Test fun outOfBoundsSamplesAreZeroFilled() {
        val row = byteArrayOf(7, 8, 9, 10)
        val source = ByteArray(4 * 4) { row[it % 4] }
        val shifted = FaceOccAlignment.Matrix2x3(
            1.0, 0.0, 2.0, 0.0, 1.0, 0.0
        )
        val expectedRow = byteArrayOf(0, 0, 7, 8)
        val expected = ByteArray(4 * 4) { expectedRow[it % 4] }
        assertArrayEquals(expected, FaceOccMaskWarper.warpNearest(4, 4, source, shifted, 4))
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
