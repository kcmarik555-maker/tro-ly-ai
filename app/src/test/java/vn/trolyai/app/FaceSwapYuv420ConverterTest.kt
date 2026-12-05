package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceSwapYuv420ConverterTest {
    private val bt709Full = FaceSwapColorProfile(
        FaceSwapColorProfile.Matrix.BT709,
        FaceSwapColorProfile.Range.FULL,
        null
    )

    @Test
    fun neutralChromaProducesNeutralGrayForEveryLumaPixel() {
        // 2x2 Y plane followed by one NV21 VU pair.
        val nv21 = byteArrayOf(32, 96, 160.toByte(), 224.toByte(), 128.toByte(), 128.toByte())
        val bgr = FaceSwapYuv420Converter.convertNv21ToBgrBytes(nv21, 2, 2, bt709Full)

        for (pixel in 0 until 4) {
            val offset = pixel * 3
            val blue = bgr[offset].toInt() and 0xff
            val green = bgr[offset + 1].toInt() and 0xff
            val red = bgr[offset + 2].toInt() and 0xff
            assertTrue(kotlin.math.abs(blue - green) <= 2)
            assertTrue(kotlin.math.abs(green - red) <= 2)
        }
        assertTrue(kotlin.math.abs(32 - (bgr[0].toInt() and 0xff)) <= 2)
        assertTrue(kotlin.math.abs(96 - (bgr[3].toInt() and 0xff)) <= 2)
        assertTrue(kotlin.math.abs(160 - (bgr[6].toInt() and 0xff)) <= 2)
        assertTrue(kotlin.math.abs(224 - (bgr[9].toInt() and 0xff)) <= 2)
    }

    @Test
    fun nv21VuOrderProducesExpectedBgrChannelOrder() {
        // High V increases red; neutral U keeps blue near the luma value.
        val nv21 = byteArrayOf(128.toByte(), 128.toByte(), 128.toByte(), 128.toByte(), 255.toByte(), 128.toByte())
        val bgr = FaceSwapYuv420Converter.convertNv21ToBgrBytes(nv21, 2, 2, bt709Full)

        assertEquals(128, bgr[0].toInt() and 0xff)
        assertTrue(kotlin.math.abs(68 - (bgr[1].toInt() and 0xff)) <= 2)
        assertEquals(255, bgr[2].toInt() and 0xff)
    }


    @Test
    fun neutralChromaKeepsGrayNeutralAcrossAllSupportedMatricesAndRanges() {
        for (matrix in FaceSwapColorProfile.Matrix.values()) {
            for (range in FaceSwapColorProfile.Range.values()) {
                val profile = FaceSwapColorProfile(matrix, range, null)
                val nv21 = byteArrayOf(
                    16, 64, 128.toByte(), 235.toByte(),
                    128.toByte(), 128.toByte()
                )
                val bgr = FaceSwapYuv420Converter.convertNv21ToBgrBytes(nv21, 2, 2, profile)
                for (pixel in 0 until 4) {
                    val offset = pixel * 3
                    val blue = bgr[offset].toInt() and 0xff
                    val green = bgr[offset + 1].toInt() and 0xff
                    val red = bgr[offset + 2].toInt() and 0xff
                    assertTrue("B/G mismatch for $matrix $range", kotlin.math.abs(blue - green) <= 1)
                    assertTrue("G/R mismatch for $matrix $range", kotlin.math.abs(green - red) <= 1)
                }
            }
        }
    }

    @Test
    fun limitedRangeNeutralBlackAndWhiteMapToDisplayEndpoints() {
        val profile = FaceSwapColorProfile(
            FaceSwapColorProfile.Matrix.BT709,
            FaceSwapColorProfile.Range.LIMITED,
            null
        )
        val nv21 = byteArrayOf(
            16, 16, 235.toByte(), 235.toByte(),
            128.toByte(), 128.toByte()
        )
        val bgr = FaceSwapYuv420Converter.convertNv21ToBgrBytes(nv21, 2, 2, profile)
        for (channel in 0 until 3) {
            assertTrue(kotlin.math.abs(bgr[channel].toInt() and 0xff) <= 1)
            assertTrue(kotlin.math.abs(bgr[channel + 3].toInt() and 0xff) <= 1)
            assertTrue(kotlin.math.abs(255 - (bgr[channel + 6].toInt() and 0xff)) <= 1)
            assertTrue(kotlin.math.abs(255 - (bgr[channel + 9].toInt() and 0xff)) <= 1)
        }
    }

    @Test
    fun rejectsOddDimensionsAndMalformedNv21Buffer() {
        try {
            FaceSwapYuv420Converter.convertNv21ToBgrBytes(
                ByteArray(6), 3, 2, bt709Full
            )
            throw AssertionError("Odd width must be rejected")
        } catch (_: IllegalArgumentException) {
        }

        try {
            FaceSwapYuv420Converter.convertNv21ToBgrBytes(
                ByteArray(5), 2, 2, bt709Full
            )
            throw AssertionError("Malformed NV21 buffer must be rejected")
        } catch (_: IllegalArgumentException) {
        }
    }
}
