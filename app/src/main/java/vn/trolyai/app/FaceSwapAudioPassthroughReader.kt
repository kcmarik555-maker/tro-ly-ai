package vn.trolyai.app

import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer

/**
 * Bounded reader for already-encoded AAC samples from one imported MP4 track.
 *
 * The returned ByteBuffer is backed by a reusable buffer owned by this reader.
 * The caller must synchronously pass each sample to the muxer before calling
 * readNext() again. This class does not start a muxer, encode audio, or decide
 * whether source and destination timestamps are mutually compatible.
 */
internal class FaceSwapAudioPassthroughReader(
    private val videoPath: String,
    private val audioTrackIndex: Int,
    private val expectedMime: String = MediaFormat.MIMETYPE_AUDIO_AAC,
    private val maxSampleBytes: Int = DEFAULT_MAX_SAMPLE_BYTES
) : Closeable {

    data class Sample(
        val data: ByteBuffer,
        val info: MediaCodec.BufferInfo
    )

    companion object {
        private const val DEFAULT_MAX_SAMPLE_BYTES = 8 * 1024 * 1024
        private const val MIN_SAMPLE_BUFFER_BYTES = 64 * 1024
    }

    private val extractor = MediaExtractor()
    private var sampleBuffer: ByteBuffer? = null
    private var opened = false
    private var closed = false
    private var lastPresentationTimeUs = -1L

    val trackFormat: MediaFormat
        get() {
            check(opened && !closed) { "Audio reader chưa sẵn sàng." }
            return extractor.getTrackFormat(audioTrackIndex)
        }

    init {
        require(expectedMime == MediaFormat.MIMETYPE_AUDIO_AAC) {
            "Chỉ hỗ trợ đọc mẫu AAC."
        }
        require(maxSampleBytes in MIN_SAMPLE_BUFFER_BYTES..DEFAULT_MAX_SAMPLE_BYTES) {
            "Giới hạn buffer mẫu AAC không hợp lệ."
        }
    }

    @Throws(IOException::class)
    fun open(): MediaFormat {
        check(!opened && !closed) { "Audio reader đã được mở hoặc đóng." }
        val source = File(videoPath)
        if (!source.isFile || !source.canRead() || source.length() <= 0L) {
            throw IOException("Không thể đọc video nguồn cho track âm thanh.")
        }
        try {
            extractor.setDataSource(source.absolutePath)
            if (audioTrackIndex !in 0 until extractor.trackCount) {
                throw IOException("Chỉ số track âm thanh không hợp lệ.")
            }
            val format = extractor.getTrackFormat(audioTrackIndex)
            val mime = format.getString(MediaFormat.KEY_MIME)
            if (mime != expectedMime) {
                throw IOException("Track âm thanh không phải AAC như metadata đã kiểm tra.")
            }
            val declaredMax = if (format.containsKey(MediaFormat.KEY_MAX_INPUT_SIZE)) {
                format.getInteger(MediaFormat.KEY_MAX_INPUT_SIZE)
            } else MIN_SAMPLE_BUFFER_BYTES
            if (declaredMax <= 0 || declaredMax > maxSampleBytes) {
                throw IOException("Kích thước mẫu AAC khai báo vượt giới hạn an toàn.")
            }
            val capacity = declaredMax.coerceAtLeast(MIN_SAMPLE_BUFFER_BYTES)
            sampleBuffer = ByteBuffer.allocateDirect(capacity)
            extractor.selectTrack(audioTrackIndex)
            opened = true
            return format
        } catch (failure: Exception) {
            close()
            if (failure is IOException) throw failure
            throw IOException("Không mở được track AAC nguồn.", failure)
        }
    }

    /**
     * Returns null at end-of-track or when the next sample reaches the
     * exclusive presentation-time limit. Consume the returned sample before
     * the next call because its data buffer is reused.
     */
    @Throws(IOException::class)
    fun readNext(maxPresentationTimeUs: Long = Long.MAX_VALUE): Sample? {
        check(opened && !closed) { "Audio reader chưa được mở." }
        require(maxPresentationTimeUs >= 0L) { "Mốc thời gian âm thanh không hợp lệ." }
        val ptsUs = extractor.sampleTime
        // MediaExtractor documents -1 as the no-more-samples sentinel.
        // Other negative values are invalid timestamps, not end-of-track.
        if (ptsUs == -1L) return null
        if (ptsUs < -1L) {
            throw IOException("Timestamp mẫu AAC âm không hợp lệ.")
        }
        // Treat the upper bound as exclusive. In particular, a sample
        // timestamped exactly at the declared video duration belongs beyond
        // the output timeline and must not be copied into the MP4.
        if (ptsUs >= maxPresentationTimeUs) return null
        if (lastPresentationTimeUs >= 0L && ptsUs <= lastPresentationTimeUs) {
            throw IOException("Timestamp mẫu AAC không tăng đơn điệu.")
        }
        var buffer = sampleBuffer ?: throw IOException("Thiếu buffer mẫu AAC.")
        var size: Int
        while (true) {
            buffer.clear()
            try {
                size = extractor.readSampleData(buffer, 0)
                break
            } catch (failure: IllegalArgumentException) {
                // Some extractor implementations reject an undersized target
                // buffer. Retry this same sample with bounded geometric growth;
                // never let an unknown KEY_MAX_INPUT_SIZE trigger unbounded RAM.
                val currentCapacity = buffer.capacity()
                if (currentCapacity >= maxSampleBytes) {
                    throw IOException("Mẫu AAC vượt giới hạn buffer an toàn.", failure)
                }
                val nextCapacity = (currentCapacity.toLong() * 2L)
                    .coerceAtMost(maxSampleBytes.toLong()).toInt()
                if (nextCapacity <= currentCapacity) {
                    throw IOException("Không thể tăng buffer mẫu AAC.", failure)
                }
                buffer = try {
                    ByteBuffer.allocateDirect(nextCapacity)
                } catch (allocationFailure: Exception) {
                    throw IOException("Không cấp phát được buffer AAC lớn hơn.", allocationFailure)
                }
                sampleBuffer = buffer
            } catch (failure: Exception) {
                throw IOException("Không đọc được mẫu AAC nguồn.", failure)
            }
        }
        if (size < 0) {
            throw IOException("Extractor không đọc được mẫu AAC có timestamp hợp lệ.")
        }
        if (size == 0 || size > buffer.capacity()) {
            throw IOException("Kích thước mẫu AAC không hợp lệ hoặc vượt buffer.")
        }
        val extractorFlags = extractor.sampleFlags
        if ((extractorFlags and MediaExtractor.SAMPLE_FLAG_ENCRYPTED) != 0) {
            throw IOException("Không hỗ trợ mẫu AAC được mã hóa.")
        }
        if ((extractorFlags and MediaExtractor.SAMPLE_FLAG_PARTIAL_FRAME) != 0) {
            throw IOException("Không hỗ trợ mẫu AAC chỉ chứa một phần khung.")
        }
        // MediaExtractor and MediaCodec use different meanings for some flag
        // bits: in particular, extractor PARTIAL_FRAME (0x4) must never be
        // forwarded as codec END_OF_STREAM (0x4).
        val codecFlags = if ((extractorFlags and MediaExtractor.SAMPLE_FLAG_SYNC) != 0) {
            MediaCodec.BUFFER_FLAG_KEY_FRAME
        } else {
            0
        }
        buffer.position(0)
        buffer.limit(size)
        val info = MediaCodec.BufferInfo().apply {
            set(0, size, ptsUs, codecFlags)
        }
        lastPresentationTimeUs = ptsUs
        return Sample(buffer, info)
    }

    /** Advance only after the caller has synchronously muxed the prior sample. */
    @Throws(IOException::class)
    fun advance(): Boolean {
        check(opened && !closed) { "Audio reader chưa được mở." }
        return try {
            extractor.advance()
        } catch (failure: Exception) {
            throw IOException("Không chuyển được sang mẫu AAC tiếp theo.", failure)
        }
    }

    override fun close() {
        if (closed) return
        closed = true
        opened = false
        sampleBuffer = null
        try {
            extractor.release()
        } catch (_: Exception) {
            // Preserve the original read/process result during cleanup.
        }
    }
}
