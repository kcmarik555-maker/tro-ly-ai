package vn.trolyai.app

import java.io.EOFException
import java.io.IOException
import java.io.InputStream

/**
 * Reads GIF image-descriptor timing without decoding pixel data.
 *
 * GIF delays are expressed in hundredths of a second. A missing or zero
 * delay is normalized to 10 ms: zero-duration samples cannot be submitted
 * to the strictly-monotonic EGL/MediaCodec timestamp path.
 */
internal object GifFrameTiming {
    data class Timeline(val frameDelaysMs: List<Int>, val durationMs: Long) {
        val frameCount: Int get() = frameDelaysMs.size

        fun presentationTimesUs(): LongArray {
            val result = LongArray(frameDelaysMs.size)
            var elapsedMs = 0L
            for (index in frameDelaysMs.indices) {
                result[index] = elapsedMs * 1_000L
                elapsedMs += frameDelaysMs[index].toLong()
            }
            return result
        }

        fun nominalFrameRate(): Int {
            if (frameDelaysMs.isEmpty()) return 1
            val sorted = frameDelaysMs.sorted()
            val median = sorted[sorted.size / 2].coerceAtLeast(1)
            return (1_000.0 / median).toInt().coerceIn(1, 60)
        }
    }

    @Throws(IOException::class)
    fun parse(
        input: InputStream,
        maxDurationMs: Long = 60_000L,
        maxFrames: Int = 6_000
    ): Timeline {
        require(maxDurationMs > 0L && maxFrames > 0)
        val reader = Reader(input)
        val signature = reader.readAscii(6)
        if (signature != "GIF87a" && signature != "GIF89a") {
            throw IOException("Chữ ký GIF không hợp lệ.")
        }

        reader.skipFully(7) // Logical Screen Descriptor
        val screenPacked = reader.readUnsignedByteAtCurrent()
        // The packed byte is byte 4 of the descriptor; parse it separately below.
        // Reader position is restored by reading the descriptor as one block.
        throw AssertionError("unreachable")
    }

    private class Reader(private val input: InputStream) {
        fun readUnsignedByte(): Int {
            val value = input.read()
            if (value < 0) throw EOFException("GIF bị cắt ngắn.")
            return value
        }

        fun readUnsignedByteAtCurrent(): Int = readUnsignedByte()

        fun readAscii(count: Int): String {
            val bytes = ByteArray(count)
            readFully(bytes)
            return String(bytes, Charsets.US_ASCII)
        }

        fun readFully(bytes: ByteArray) {
            var offset = 0
            while (offset < bytes.size) {
                val count = input.read(bytes, offset, bytes.size - offset)
                if (count < 0) throw EOFException("GIF bị cắt ngắn.")
                if (count == 0) continue
                offset += count
            }
        }

        fun skipFully(count: Int) {
            var remaining = count
            while (remaining > 0) {
                val skipped = input.skip(remaining.toLong()).toInt()
                if (skipped > 0) {
                    remaining -= skipped
                } else {
                    readUnsignedByte()
                    remaining--
                }
            }
        }

        fun skipSubBlocks() {
            while (true) {
                val size = readUnsignedByte()
                if (size == 0) return
                skipFully(size)
            }
        }
    }
}
