package vn.trolyai.app

import java.io.File
import java.io.RandomAccessFile
import java.io.IOException

/**
 * RIFF/WebP container inspection. Detect animation before BitmapFactory can
 * silently return only the still poster/first frame of an animated WebP.
 */
internal object WebpAnimationInspector {
    @Throws(IOException::class)
    fun isAnimated(file: File): Boolean {
        return RandomAccessFile(file, "r").use { input ->
            if (input.length() < 12L) return@use false
            val riff = ByteArray(4)
            input.readFully(riff)
            if (!riff.contentEquals("RIFF".toByteArray(Charsets.US_ASCII))) return@use false
            input.seek(8L)
            val webp = ByteArray(4)
            input.readFully(webp)
            if (!webp.contentEquals("WEBP".toByteArray(Charsets.US_ASCII))) return@use false

            var offset = 12L
            val fileLength = input.length()
            while (offset + 8L <= fileLength) {
                input.seek(offset)
                val chunkId = ByteArray(4)
                input.readFully(chunkId)
                val chunkName = String(chunkId, Charsets.US_ASCII)
                val sizeBytes = ByteArray(4)
                input.readFully(sizeBytes)
                val chunkSize = (sizeBytes[0].toLong() and 0xff) or
                    ((sizeBytes[1].toLong() and 0xff) shl 8) or
                    ((sizeBytes[2].toLong() and 0xff) shl 16) or
                    ((sizeBytes[3].toLong() and 0xff) shl 24)
                if (chunkSize < 0L || offset + 8L + chunkSize > fileLength) {
                    throw IOException("Chunk WebP bị cắt cụt hoặc vượt quá kích thước tệp.")
                }
                if (chunkName == "ANIM" || chunkName == "ANMF") return@use true
                if (chunkName == "VP8X" && chunkSize >= 1L) {
                    input.seek(offset + 8L)
                    val flags = input.read()
                    if (flags < 0) throw IOException("Thiếu cờ mở rộng VP8X.")
                    if ((flags and 0x02) != 0) return@use true
                }
                offset += 8L + chunkSize + (chunkSize and 1L)
            }
            false
        }
    }
}
