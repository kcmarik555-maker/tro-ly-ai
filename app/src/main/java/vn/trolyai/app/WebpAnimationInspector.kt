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
            val riffSizeBytes = ByteArray(4)
            input.readFully(riffSizeBytes)
            val riffSize = readUint32(riffSizeBytes)
            if (riffSize < 4L || riffSize + 8L > input.length()) {
                throw IOException("Kích thước RIFF WebP không hợp lệ.")
            }
            val containerEnd = riffSize + 8L
            input.seek(8L)
            val webp = ByteArray(4)
            input.readFully(webp)
            if (!webp.contentEquals("WEBP".toByteArray(Charsets.US_ASCII))) return@use false

            var offset = 12L
            while (offset + 8L <= containerEnd) {
                input.seek(offset)
                val chunkId = ByteArray(4)
                input.readFully(chunkId)
                val chunkName = String(chunkId, Charsets.US_ASCII)
                val sizeBytes = ByteArray(4)
                input.readFully(sizeBytes)
                val chunkSize = readUint32(sizeBytes)
                val paddedChunkEnd = offset + 8L + chunkSize + (chunkSize and 1L)
                if (paddedChunkEnd > containerEnd) {
                    throw IOException("Chunk WebP bị cắt cụt hoặc vượt quá kích thước RIFF.")
                }
                if (chunkName == "ANIM" || chunkName == "ANMF") return@use true
                if (chunkName == "VP8X" && chunkSize != 10L) {
                    throw IOException("Chunk VP8X phải có đúng 10 byte.")
                }
                if (chunkName == "VP8X") {
                    input.seek(offset + 8L)
                    val flags = input.read()
                    if (flags < 0) throw IOException("Thiếu cờ mở rộng VP8X.")
                    if ((flags and 0x02) != 0) return@use true
                }
                offset = paddedChunkEnd
            }
            if (offset != containerEnd) {
                throw IOException("Cấu trúc chunk WebP không khớp kích thước RIFF.")
            }
            false
        }
    }

    private fun readUint32(bytes: ByteArray): Long =
        (bytes[0].toLong() and 0xff) or
            ((bytes[1].toLong() and 0xff) shl 8) or
            ((bytes[2].toLong() and 0xff) shl 16) or
            ((bytes[3].toLong() and 0xff) shl 24)
}
