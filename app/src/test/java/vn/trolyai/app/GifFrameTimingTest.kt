package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.IOException

class GifFrameTimingTest {
    @Test
    fun preservesDifferentGraphicControlDelaysAndCumulativeTimestamps() {
        val timeline = GifFrameTiming.parse(gif(gce(5) + image(), gce(23) + image()).inputStream())
        assertEquals(listOf(50, 230), timeline.frameDelaysMs)
        assertEquals(280L, timeline.durationMs)
        assertEquals(listOf(0L, 50_000L), timeline.presentationTimesUs().toList())
        assertEquals(280_000L, timeline.terminalPresentationTimeUs())
        assertEquals(230_000L, timeline.terminalPresentationTimeUs() - timeline.presentationTimesUs().last())
    }

    @Test
    fun usesSafeMinimumForZeroAndMissingGraphicControlDelay() {
        val timeline = GifFrameTiming.parse(gif(gce(0) + image(), image()).inputStream())
        assertEquals(listOf(10, 10), timeline.frameDelaysMs)
        assertEquals(20L, timeline.durationMs)
        assertEquals(20_000L, timeline.terminalPresentationTimeUs())
    }

    @Test
    fun skipsNonGraphicControlExtensionsAndLocalColorTables() {
        val comment = byteArrayOf(0x21, 0xfe.toByte(), 3, 65, 66, 67, 0)
        val localPaletteImage = image(localPalette = true)
        val timeline = GifFrameTiming.parse(gif(comment + gce(12) + localPaletteImage).inputStream())
        assertEquals(listOf(120), timeline.frameDelaysMs)
    }

    @Test
    fun rejectsTruncatedOrUnknownBlocks() {
        assertThrows(IOException::class.java) {
            GifFrameTiming.parse(ByteArrayInputStream("GIF89a".toByteArray()))
        }
        assertThrows(IOException::class.java) {
            GifFrameTiming.parse(gif(byteArrayOf(0x22)).inputStream())
        }
    }

    @Test
    fun rejectsPlainTextGraphicExtensionInsteadOfMisaligningFrameTiming() {
        val plainText = byteArrayOf(
            0x21, 0x01, 12,
            0, 0, 0, 0, 1, 0, 1, 0, 8, 8, 0, 0,
            0x3b
        )
        assertThrows(IOException::class.java) {
            GifFrameTiming.parse(gif(gce(25) + plainText + image()).inputStream())
        }
    }

    @Test
    fun enforcesFrameAndDurationLimits() {
        assertThrows(IOException::class.java) {
            GifFrameTiming.parse(gif(image(), image()).inputStream(), maxFrames = 1)
        }
        assertThrows(IOException::class.java) {
            GifFrameTiming.parse(gif(gce(20) + image()).inputStream(), maxDurationMs = 100)
        }
    }

    private fun gif(vararg blocks: ByteArray): ByteArray {
        val header = "GIF89a".toByteArray() +
            byteArrayOf(1, 0, 1, 0, 0, 0, 0)
        return header + blocks.fold(ByteArray(0)) { acc, block -> acc + block } +
            byteArrayOf(0x3b)
    }

    private fun gce(delayHundredths: Int): ByteArray = byteArrayOf(
        0x21, 0xf9.toByte(), 4, 0,
        (delayHundredths and 0xff).toByte(),
        ((delayHundredths shr 8) and 0xff).toByte(),
        0, 0
    )

    private fun image(localPalette: Boolean = false): ByteArray {
        val packed = if (localPalette) 0x80 else 0
        val descriptor = byteArrayOf(
            0x2c, 0, 0, 0, 0, 1, 0, 1, 0, packed.toByte()
        )
        val palette = if (localPalette) ByteArray(6) else ByteArray(0)
        return descriptor + palette + byteArrayOf(2, 1, 0, 0)
    }
}
