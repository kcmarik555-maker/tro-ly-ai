package vn.trolyai.app

import java.io.File
import java.io.FileInputStream
import java.io.IOException

/**
 * Streaming source for animated WebP. libwebp composites blend/disposal into
 * a single RGBA canvas; only the current frame is exposed to the caller.
 *
 * Ownership: close() must be called by the transcoder in a finally block.
 * Do not collect frames in a list: process and release each RGBA array before
 * requesting the next one to keep peak memory bounded on mobile devices.
 */
internal class AnimatedWebpFrameSource private constructor(
    private val decoder: NativeWebpDecoder,
    private val handle: Long,
    val width: Int,
    val height: Int,
    val frameCount: Int,
    val loopCount: Int
) : AutoCloseable {
    data class Frame(
        val rgba: ByteArray,
        /** Start time on the original WebP timeline. */
        val presentationTimeMs: Int,
        /** Original frame hold duration, derived from libwebp's cumulative end time. */
        val durationMs: Int
    )

    private var decodedFrames = 0
    private var previousEndTimeMs = 0
    val totalDurationMs: Long get() = previousEndTimeMs.toLong()
    private var closed = false

    @Throws(IOException::class)
    fun nextFrame(): Frame? {
        check(!closed) { "Nguồn WEBP đã đóng." }
        if (decodedFrames >= frameCount) return null

        val rgba = try {
            decoder.nextFrameNative(handle)
        } catch (failure: Exception) {
            throw IOException("Bộ giải mã WEBP gặp lỗi khi đọc khung hình.", failure)
        } ?: throw IOException("WEBP động bị thiếu khung hình hoặc dữ liệu đã hỏng.")

        // Until the Frame is returned, this method owns the decoded array.
        // Clear it on every validation/timestamp failure so a rejected frame
        // does not leave a full-canvas RGBA buffer waiting for garbage collection.
        var ownershipTransferred = false
        try {
            val expectedBytes = width.toLong() * height.toLong() * 4L
            if (expectedBytes > Int.MAX_VALUE || rgba.size.toLong() != expectedBytes) {
                throw IOException("Kích thước RGBA của khung WEBP không khớp canvas.")
            }

            val endTimeMs = try {
                decoder.timestampNative(handle)
            } catch (failure: Exception) {
                throw IOException("Không đọc được mốc thời gian WEBP.", failure)
            }
            val duration = endTimeMs - previousEndTimeMs
            if (duration <= 0 || endTimeMs > MAX_DURATION_MS) {
                throw IOException("WEBP có mốc thời gian không hợp lệ hoặc dài quá 60 giây.")
            }

            val frame = Frame(
                rgba = rgba,
                presentationTimeMs = previousEndTimeMs,
                durationMs = duration
            )
            previousEndTimeMs = endTimeMs
            decodedFrames++
            ownershipTransferred = true
            return frame
        } finally {
            if (!ownershipTransferred) rgba.fill(0)
        }
    }

    override fun close() {
        if (closed) return
        closed = true
        try {
            decoder.closeNative(handle)
        } catch (_: Throwable) {
            // Native teardown is best-effort; the handle is no longer reused.
        }
    }

    companion object {
        private const val MAX_INPUT_BYTES = 100L * 1024L * 1024L
        private const val MAX_FRAMES = 6_000
        private const val MAX_PIXELS = 8_000_000L
        private const val MAX_DIMENSION = 8_192
        private const val MAX_DURATION_MS = 60_000

        /**
         * Opens only animated WebP. Input is bounded before JNI; native libwebp
         * owns its own compressed copy after openNative returns.
         */
        @Throws(IOException::class)
        fun open(file: File): AnimatedWebpFrameSource {
            if (!file.isFile || file.length() <= 0L) {
                throw IOException("Không tìm thấy tệp WEBP hoặc tệp rỗng.")
            }
            if (file.length() > MAX_INPUT_BYTES) {
                throw IOException("WEBP vượt giới hạn 100 MB.")
            }
            if (!WebpAnimationInspector.isAnimated(file)) {
                throw IOException("Tệp đã chọn không phải WEBP động.")
            }
            if (!NativeAi.isAvailable) {
                throw IOException("Không tải được bộ giải mã WEBP native.")
            }

            val encoded = readBounded(file)
            val decoder = NativeWebpDecoder()
            val handle = try {
                decoder.openNative(encoded)
            } catch (failure: Exception) {
                throw IOException("Không khởi tạo được bộ giải mã WEBP.", failure)
            } finally {
                // Native open copies the compressed payload into its own state.
                encoded.fill(0)
            }
            if (handle == 0L) throw IOException("WEBP động không hợp lệ hoặc không được hỗ trợ.")

            try {
                val info = decoder.infoNative(handle)
                    ?: throw IOException("Không đọc được thông tin canvas WEBP.")
                if (info.size < 4) throw IOException("Thông tin WEBP không đầy đủ.")
                val width = info[0]
                val height = info[1]
                val frames = info[2]
                val loops = info[3]
                if (width !in 2..MAX_DIMENSION || height !in 2..MAX_DIMENSION ||
                    width.toLong() * height.toLong() > MAX_PIXELS
                ) throw IOException("Canvas WEBP vượt giới hạn 8 megapixel.")
                if (frames !in 1..MAX_FRAMES) {
                    throw IOException("WEBP phải có tối đa 6.000 khung hình.")
                }
                return AnimatedWebpFrameSource(
                    decoder, handle, width, height, frames, loops.coerceAtLeast(0)
                )
            } catch (failure: Exception) {
                try { decoder.closeNative(handle) } catch (_: Throwable) { }
                if (failure is IOException) throw failure
                throw IOException("Không thể mở WEBP động: ${failure.message ?: "lỗi không rõ"}.", failure)
            }
        }

        private fun readBounded(file: File): ByteArray {
            val initialLength = file.length()
            if (initialLength !in 1..MAX_INPUT_BYTES) {
                throw IOException("Kích thước WEBP không hợp lệ hoặc vượt 100 MB.")
            }
            // Allocate exactly once: ByteArrayOutputStream.toByteArray() would
            // duplicate up to 100 MB immediately before JNI makes its native copy.
            val encoded = ByteArray(initialLength.toInt())
            try {
                FileInputStream(file).use { input ->
                    var offset = 0
                    while (offset < encoded.size) {
                        val count = input.read(encoded, offset, encoded.size - offset)
                        if (count < 0) throw IOException("Tệp WEBP bị cắt cụt trong khi đọc.")
                        if (count == 0) continue
                        offset += count
                    }
                    if (input.read() != -1) {
                        throw IOException("Tệp WEBP thay đổi trong khi đang đọc.")
                    }
                }
                return encoded
            } catch (failure: Exception) {
                encoded.fill(0)
                throw failure
            }
        }
    }
}
