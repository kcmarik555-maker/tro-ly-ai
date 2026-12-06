package vn.trolyai.app

import java.io.EOFException
import java.io.IOException
import java.io.InputStream

/**
 * Reads GIF image-descriptor timing without decoding pixel data.
 * GIF delays are expressed in hundredths of a second. Missing or zero delays
 * are normalized to 10 ms so EGL presentation timestamps remain strictly increasing.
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

        /** End timestamp used for a terminal hold sample so the last frame keeps its full GIF delay. */
        fun terminalPresentationTimeUs(): Long = durationMs * 1_000L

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
        val screen = reader.readBytes(7)
        val screenPacked = screen[4].toInt() and 0xff
        if ((screenPacked and 0x80) != 0) {
            reader.skipFully(3 * (1 shl ((screenPacked and 0x07) + 1)))
        }

        val delays = ArrayList<Int>()
        var pendingDelayMs = DEFAULT_DELAY_MS
        var totalDurationMs = 0L
        var trailerFound = false
        while (!trailerFound) {
            when (val marker = reader.readUnsignedByte()) {
                TRAILER -> trailerFound = true
                EXTENSION_INTRODUCER -> {
                    when (val label = reader.readUnsignedByte()) {
                        PLAIN_TEXT_LABEL -> throw IOException(
                            "GIF chứa Plain Text Extension; hiện chưa hỗ trợ dựng chính xác khung chữ này."
                        )
                        GRAPHIC_CONTROL_LABEL -> {
                            val blockSize = reader.readUnsignedByte()
                            if (blockSize != 4) throw IOException("Khối Graphic Control Extension sai kích thước.")
                            reader.skipFully(1) // packed disposal/transparency flags
                            val delay = reader.readUnsignedByte() or
                                (reader.readUnsignedByte() shl 8)
                            reader.skipFully(1) // transparent color index
                            if (reader.readUnsignedByte() != 0) {
                                throw IOException("Khối Graphic Control Extension thiếu byte kết thúc.")
                            }
                            pendingDelayMs = (delay * 10).coerceAtLeast(MIN_FRAME_DELAY_MS)
                        }
                        else -> reader.skipSubBlocks()
                    }
                }
                IMAGE_SEPARATOR -> {
                    val descriptor = reader.readBytes(9)
                    val imagePacked = descriptor[8].toInt() and 0xff
                    if ((imagePacked and 0x80) != 0) {
                        reader.skipFully(3 * (1 shl ((imagePacked and 0x07) + 1)))
                    }
                    reader.readUnsignedByte() // LZW minimum code size
                    reader.skipSubBlocks()
                    if (delays.size >= maxFrames) {
                        throw IOException("GIF có quá nhiều khung hình.")
                    }
                    totalDurationMs += pendingDelayMs.toLong()
                    if (totalDurationMs > maxDurationMs) {
                        throw IOException("Thời lượng GIF vượt giới hạn cho phép.")
                    }
                    delays.add(pendingDelayMs)
                    pendingDelayMs = DEFAULT_DELAY_MS
                }
                else -> throw IOException("Khối GIF không hợp lệ: 0x${marker.toString(16)}.")
            }
        }
        if (delays.isEmpty()) throw IOException("GIF không chứa khung hình.")
        return Timeline(delays.toList(), totalDurationMs)
    }

    private class Reader(private val input: InputStream) {
        fun readUnsignedByte(): Int {
            val value = input.read()
            if (value < 0) throw EOFException("GIF bị cắt ngắn.")
            return value
        }

        fun readAscii(count: Int): String = String(readBytes(count), Charsets.US_ASCII)

        fun readBytes(count: Int): ByteArray {
            val bytes = ByteArray(count)
            var offset = 0
            while (offset < count) {
                val read = input.read(bytes, offset, count - offset)
                if (read < 0) throw EOFException("GIF bị cắt ngắn.")
                if (read == 0) continue
                offset += read
            }
            return bytes
        }

        fun skipFully(count: Int) {
            var remaining = count
            while (remaining > 0) {
                val skipped = input.skip(remaining.toLong()).toInt()
                if (skipped > 0) remaining -= skipped
                else {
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

    private const val DEFAULT_DELAY_MS = 10
    private const val MIN_FRAME_DELAY_MS = 10
    private const val EXTENSION_INTRODUCER = 0x21
    private const val GRAPHIC_CONTROL_LABEL = 0xf9
    private const val PLAIN_TEXT_LABEL = 0x01
    private const val IMAGE_SEPARATOR = 0x2c
    private const val TRAILER = 0x3b
}
