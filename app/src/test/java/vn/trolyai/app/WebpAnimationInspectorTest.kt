package vn.trolyai.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.IOException

class WebpAnimationInspectorTest {
    @Test
    fun detectsAnimationFlagInVp8xChunk() {
        val vp8xPayload = ByteArray(10).apply { this[0] = 0x02 }
        assertTrue(inspect(webpChunk("VP8X", vp8xPayload)))
    }

    @Test
    fun detectsAnimAndAnmfChunksEvenWithoutVp8x() {
        assertTrue(inspect(webpChunk("ANIM", ByteArray(6))))
        assertTrue(inspect(webpChunk("ANMF", ByteArray(16))))
    }

    @Test
    fun rejectsMalformedVp8xAndRiffLengths() {
        org.junit.Assert.assertThrows(IOException::class.java) {
            inspect(webpChunk("VP8X", byteArrayOf(0x02)))
        }
        val valid = webpChunk("VP8 ", byteArrayOf(1, 2, 3))
        val badRiffSize = valid.copyOf().apply { this[4] = 0x7f }
        org.junit.Assert.assertThrows(IOException::class.java) {
            inspect(badRiffSize)
        }
    }

    @Test
    fun doesNotMarkSimpleStillWebpAsAnimated() {
        assertFalse(inspect(webpChunk("VP8 ", byteArrayOf(1, 2, 3))))
        assertFalse(inspect(webpChunk("VP8X", ByteArray(10))))
    }

    @Test
    fun rejectsTruncatedChunkInsteadOfTreatingItAsStill() {
        val file = tempFile(
            "RIFF".toByteArray() + littleEndian(20) + "WEBP".toByteArray() +
                "ANMF".toByteArray() + littleEndian(40) + byteArrayOf(1, 2, 3)
        )
        try {
            org.junit.Assert.assertThrows(IOException::class.java) {
                WebpAnimationInspector.isAnimated(file)
            }
        } finally {
            file.delete()
        }
    }

    private fun inspect(bytes: ByteArray): Boolean {
        val file = tempFile(bytes)
        return try {
            WebpAnimationInspector.isAnimated(file)
        } finally {
            file.delete()
        }
    }

    private fun webpChunk(name: String, payload: ByteArray): ByteArray {
        val chunk = name.toByteArray() + littleEndian(payload.size) + payload +
            if (payload.size % 2 == 1) byteArrayOf(0) else ByteArray(0)
        val body = "WEBP".toByteArray() + chunk
        return "RIFF".toByteArray() + littleEndian(body.size) + body
    }

    private fun littleEndian(value: Int): ByteArray = byteArrayOf(
        (value and 0xff).toByte(),
        ((value shr 8) and 0xff).toByte(),
        ((value shr 16) and 0xff).toByte(),
        ((value shr 24) and 0xff).toByte()
    )

    private fun tempFile(bytes: ByteArray): File =
        File.createTempFile("webp-inspector-", ".webp").apply { writeBytes(bytes) }
}
