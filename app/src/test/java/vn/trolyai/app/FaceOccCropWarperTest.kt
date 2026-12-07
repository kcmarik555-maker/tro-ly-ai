package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceOccCropWarperTest {
    @Test
    fun identityTransformPreservesInteriorPixels() {
        val width = 12
        val height = 12
        val source = ByteArray(width * height * 3) { (it % 251).toByte() }
        val identity = FaceOccAlignment.Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        val result = FaceOccCropWarper.warpBgr(width, height, source, identity, 8)

        // The crop is padded at the right/bottom edges according to the
        // upstream corner convention; the central region remains unchanged.
        for (y in 1 until 6) {
            for (x in 1 until 6) {
                val offset = (y * 8 + x) * 3
                val sourceOffset = (y * width + x) * 3
                for (c in 0..2) {
                    assertEquals(source[sourceOffset + c], result[offset + c])
                }
            }
        }
    }

    @Test
    fun constantImageRemainsConstantAfterWarpAndPaddingBlur() {
        val source = ByteArray(20 * 20 * 3) { 91.toByte() }
        val transform = FaceOccAlignment.Matrix2x3(
            0.5, 0.0, 2.0, 0.0, 0.5, 2.0
        )
        val result = FaceOccCropWarper.warpBgr(20, 20, source, transform, 16)
        assertArrayEquals(ByteArray(result.size) { 91.toByte() }, result)
    }

    @Test
    fun rejectsMalformedBufferAndNonSimilarityMatrix() {
        val identity = FaceOccAlignment.Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccCropWarper.warpBgr(4, 4, ByteArray(2), identity, 4)
        }
        val shear = FaceOccAlignment.Matrix2x3(1.0, 0.1, 0.0, 0.0, 1.0, 0.0)
        assertThrows(IllegalArgumentException::class.java) {
            FaceOccCropWarper.warpBgr(4, 4, ByteArray(4 * 4 * 3), shear, 4)
        }
    }
    @Test
    fun rejectsTargetDimensionsThatOverflowBufferSize() {
        val identity = FaceOccAlignment.Matrix2x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        assertThrows(ArithmeticException::class.java) {
            FaceOccCropWarper.warpBgr(2, 2, ByteArray(12), identity, Int.MAX_VALUE)
        }
    }

    @Test
    fun fractionalTransformUsesQuantizedBilinearInterpolation() {
        val width = 20
        val height = 20
        val source = ByteArray(width * height * 3)
        for (y in 0 until height) for (x in 0 until width) {
            val offset = (y * width + x) * 3
            source[offset] = (x * 3 + y * 5).toByte()
            source[offset + 1] = (x * 4 + y * 2).toByte()
            source[offset + 2] = (x * 2 + y * 3).toByte()
        }
        val transform = FaceOccAlignment.Matrix2x3(
            0.55, 0.0, 2.0,
            0.0, 0.55, 2.0
        )

        val result = FaceOccCropWarper.warpBgr(width, height, source, transform, 8)

        // Crop pixel (4,4) inverse-maps to source (2/0.55, 2/0.55).
        // OpenCV INTER_LINEAR quantizes both fractions to 20/32 = 0.625.
        // The source channels are linear ramps, so the expected rounded
        // BGR values are independently calculable as (29, 22, 18).
        val offset = (4 * 8 + 4) * 3
        assertEquals(29, result[offset].toInt() and 0xff)
        assertEquals(22, result[offset + 1].toInt() and 0xff)
        assertEquals(18, result[offset + 2].toInt() and 0xff)
    }

}
