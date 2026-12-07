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
    fun fractionalTransformMatchesPinnedOpenCvInterpolationFixture() {
        val width = 12
        val height = 11
        val source = ByteArray(width * height * 3) { index ->
            val pixel = index / 3
            val channel = index % 3
            val x = pixel % width
            val y = pixel / width
            val value = when (channel) {
                0 -> (x * 17 + y * 3) % 256
                1 -> (x * 5 + y * 23) % 256
                else -> (x * 11 + y * 7) % 256
            }
            value.toByte()
        }
        val transform = FaceOccAlignment.Matrix2x3(
            0.55, 0.0, -2.2,
            0.0, 0.55, -1.1
        )

        val result = FaceOccCropWarper.warpBgr(width, height, source, transform, 16)
        val digest = java.security.MessageDigest.getInstance("SHA-256")
            .digest(result)
            .joinToString("") { "%02x".format(it) }

        // Generated with the pinned upstream FaceOcc process_img path:
        // cv2.warpAffine(INTER_LINEAR, BORDER_REFLECT_101), then cv2.blur(10,10)
        // over the exact two-corner padding mask.
        assertEquals(
            "be7c79140c856bd3a9d687d748588d24d6251bbf1d039b6c441732aed48579df",
            digest
        )
    }

}
