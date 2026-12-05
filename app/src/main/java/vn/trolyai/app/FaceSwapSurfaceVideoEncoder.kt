package vn.trolyai.app

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.view.Surface
import java.io.Closeable
import java.io.File
import java.io.IOException

/**
 * First-stage AVC surface encoder with optional passthrough of already-encoded
 * source AAC samples. Frames must be rendered into [inputSurface] by a
 * caller-owned EGL pipeline; this class drains encoded samples to the MP4 muxer.
 * It does not perform YUV conversion, EGL rendering, audio decoding/encoding,
 * or face processing.
 *
 * Use from one worker thread. The output directory supplied to the muxer must
 * be app-private. AAC metadata validation is conservative preflight only and
 * does not establish bitstream compatibility or A/V synchronization.
 */
internal class FaceSwapSurfaceVideoEncoder(
    private val outputDirectory: File,
    private val width: Int,
    private val height: Int,
    private val frameRate: Int,
    private val bitrate: Int,
    private val rotationDegrees: Int = 0,
    private val audioTrackFormat: MediaFormat? = null,
    private val colorProfile: FaceSwapColorProfile? = null
) : Closeable {

    companion object {
        private const val MIME = MediaFormat.MIMETYPE_VIDEO_AVC
        private const val DRAIN_TIMEOUT_US = 10_000L
        private const val MAX_DRAIN_ITERATIONS = 3_000

        /**
         * Conservative starting bitrate heuristic for AVC mobile exports.
         * Callers may tune quality, but should clamp to product/storage limits.
         * This is not a quality guarantee and must be measured on-device.
         */
        fun recommendedBitrate(width: Int, height: Int, frameRate: Int): Int {
            require(width in 16..3840 && height in 16..2160)
            require(width % 2 == 0 && height % 2 == 0)
            require(frameRate in 1..60)
            val estimate = width.toLong() * height.toLong() * frameRate.toLong() * 0.10
            return estimate.toLong().coerceIn(800_000L, 16_000_000L).toInt()
        }
    }

    private var codec: MediaCodec? = null
    private var muxer: FaceSwapMp4Muxer? = null
    private var surface: Surface? = null
    private var started = false
    private var trackAdded = false
    private var outputEnded = false
    private var closed = false
    private var outputFile: File? = null
    @Volatile private var cancelRequested = false

    init {
        require(width in 16..3840 && height in 16..2160) { "Kích thước video đầu ra không hợp lệ." }
        require(width % 2 == 0 && height % 2 == 0) { "Kích thước AVC phải là số chẵn." }
        require(frameRate in 1..60) { "Tốc độ khung hình không hợp lệ." }
        require(bitrate in 100_000..40_000_000) { "Bitrate đầu ra không hợp lệ." }
        require(rotationDegrees in setOf(0, 90, 180, 270)) { "Thông tin xoay video không hợp lệ." }
        audioTrackFormat?.let { format ->
            val mime = format.getString(MediaFormat.KEY_MIME)
            val sampleRate = if (format.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            } else 0
            val channelCount = if (format.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            } else 0
            val profile = if (format.containsKey(MediaFormat.KEY_AAC_PROFILE)) {
                format.getInteger(MediaFormat.KEY_AAC_PROFILE)
            } else -1
            val codecSpecificData = try {
                format.getByteBuffer("csd-0")
            } catch (_: Exception) {
                null
            }
            val supportedProfiles = setOf(
                MediaCodecInfo.CodecProfileLevel.AACObjectLC,
                MediaCodecInfo.CodecProfileLevel.AACObjectHE,
                MediaCodecInfo.CodecProfileLevel.AACObjectHE_PS
            )
            require(mime == MediaFormat.MIMETYPE_AUDIO_AAC) {
                "Chỉ hỗ trợ đăng ký track AAC."
            }
            require(sampleRate in 8_000..192_000 && channelCount in 1..8) {
                "Thông số track AAC không hợp lệ."
            }
            require(profile in supportedProfiles) {
                "Profile AAC không được hỗ trợ hoặc chưa xác định."
            }
            require(codecSpecificData != null && codecSpecificData.remaining() > 0) {
                "Track AAC thiếu dữ liệu cấu hình codec (csd-0)."
            }
        }
    }

    /** Configure and start the encoder; render frames into the returned Surface using EGL. */
    @Synchronized
    @Throws(IOException::class)
    fun start(): Surface {
        check(!closed && !started) { "Encoder đã được khởi tạo hoặc đóng." }
        val candidates = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.filter { candidate ->
            candidate.isEncoder && candidate.supportedTypes.any { it.equals(MIME, ignoreCase = true) } &&
                try {
                    candidate.getCapabilitiesForType(MIME).colorFormats.contains(
                        MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface
                    )
                } catch (_: Exception) {
                    false
                }
        }
        if (candidates.isEmpty()) throw IOException("Thiết bị không có encoder AVC nhận Surface.")

        var lastFailure: Exception? = null
        for (candidate in candidates) {
            if (cancelRequested) {
                lastFailure = IOException("Tác vụ mã hóa đã bị hủy.")
                break
            }
            var candidateCodec: MediaCodec? = null
            var candidateSurface: Surface? = null
            var candidateStarted = false
            var candidateMuxer: FaceSwapMp4Muxer? = null
            try {
                // Build a fresh format and codec instance for each candidate:
                // support declarations do not guarantee configure/start succeeds.
                val format = MediaFormat.createVideoFormat(MIME, width, height).apply {
                    setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                    setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
                    setInteger(MediaFormat.KEY_FRAME_RATE, frameRate)
                    setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
                    colorProfile?.let { profile ->
                        setInteger(MediaFormat.KEY_COLOR_STANDARD, when (profile.matrix) {
                            FaceSwapColorProfile.Matrix.BT601 -> MediaFormat.COLOR_STANDARD_BT601_NTSC
                            FaceSwapColorProfile.Matrix.BT709 -> MediaFormat.COLOR_STANDARD_BT709
                            FaceSwapColorProfile.Matrix.BT2020_NCL -> MediaFormat.COLOR_STANDARD_BT2020
                        })
                        setInteger(MediaFormat.KEY_COLOR_RANGE, when (profile.range) {
                            FaceSwapColorProfile.Range.LIMITED -> MediaFormat.COLOR_RANGE_LIMITED
                            FaceSwapColorProfile.Range.FULL -> MediaFormat.COLOR_RANGE_FULL
                        })
                        profile.transfer?.let { setInteger(MediaFormat.KEY_COLOR_TRANSFER, it) }
                    }
                }
                candidateCodec = MediaCodec.createByCodecName(candidate.name)
                candidateCodec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                if (cancelRequested) {
                    throw IOException("Tác vụ mã hóa đã bị hủy.")
                }
                candidateSurface = candidateCodec.createInputSurface()
                if (cancelRequested) {
                    throw IOException("Tác vụ mã hóa đã bị hủy.")
                }
                candidateCodec.start()
                candidateStarted = true

                // Construct the muxer before publishing candidate resources into
                // object state. If construction fails, the catch block can release
                // the local codec/surface without leaving stale fields behind.
                candidateMuxer = FaceSwapMp4Muxer(outputDirectory, rotationDegrees)
                // Register known source-audio format before the first encoded
                // video output format starts the muxer. Callers must only pass
                // a format that has passed an explicit compatibility check.
                if (audioTrackFormat != null) {
                    candidateMuxer.addAudioTrack(audioTrackFormat)
                }
                if (cancelRequested) {
                    throw IOException("Tác vụ mã hóa đã bị hủy.")
                }
                codec = candidateCodec
                surface = candidateSurface
                muxer = candidateMuxer
                candidateMuxer = null
                started = true
                return candidateSurface
            } catch (failure: Exception) {
                lastFailure = failure
                try {
                    candidateMuxer?.abort()
                } catch (_: Exception) {
                    // Do not leave an incomplete output if optional track setup fails.
                }
                try {
                    if (candidateStarted) candidateCodec?.stop()
                } catch (_: Exception) {
                    // A partially started codec may reject stop().
                }
                try {
                    candidateCodec?.release()
                } catch (_: Exception) {
                    // Continue to the next advertised Surface encoder.
                }
                try {
                    candidateSurface?.release()
                } catch (_: Exception) {
                    // Release the candidate input Surface before retrying.
                }
                if (cancelRequested) break
            }
        }

        closed = true
        if (cancelRequested) {
            throw IOException("Tác vụ mã hóa đã bị hủy.", lastFailure)
        }
        throw IOException(
            "Không khởi tạo được encoder AVC Surface: ${lastFailure?.message ?: "không rõ nguyên nhân"}",
            lastFailure
        )
    }

    /**
     * Write one already-encoded source-audio sample. The caller owns the
     * extractor and must preserve strictly increasing timestamps within the
     * audio track. This method does not coordinate global audio/video ordering
     * or guarantee perceptual synchronization. It is available only when an
     * audio format was registered before muxer start.
     */
    /** Request worker-thread cancellation without racing codec resource release. */
    fun requestCancel() {
        cancelRequested = true
    }

    @Synchronized
    @Throws(IOException::class)
    fun writeAudioSample(data: java.nio.ByteBuffer, info: MediaCodec.BufferInfo) {
        check(started && !closed) { "Encoder chưa sẵn sàng." }
        if (cancelRequested) throw IOException("Tác vụ mã hóa đã bị hủy.")
        if (audioTrackFormat == null) {
            throw IOException("Encoder chưa đăng ký track âm thanh.")
        }
        // The muxer cannot accept any sample until the encoder publishes its
        // output format and the video track is registered. Give that format
        // event a bounded opportunity to arrive before writing the first AAC
        // sample; never buffer an unbounded number of compressed samples.
        var attempts = 0
        while (!trackAdded && attempts < 50) {
            drain(endOfStream = false)
            attempts++
        }
        if (cancelRequested) {
            abortAfterFailure()
            throw IOException("Tác vụ mã hóa đã bị hủy.")
        }
        if (!trackAdded) {
            abortAfterFailure()
            throw IOException("Encoder chưa cung cấp định dạng video để bắt đầu muxer.")
        }
        try {
            if (cancelRequested) throw IOException("Tác vụ mã hóa đã bị hủy.")
            muxer?.writeAudioSample(data, info)
                ?: throw IOException("Bộ ghép MP4 không còn sẵn sàng.")
        } catch (failure: Exception) {
            abortAfterFailure()
            if (failure is IOException) throw failure
            throw IOException("Không ghi được mẫu âm thanh nguồn.", failure)
        }
    }

    /**
     * Drain available output. Call repeatedly while rendering. When input EOS
     * has been signalled, call with endOfStream=true until it returns true.
     */
    @Synchronized
    @Throws(IOException::class)
    fun drain(endOfStream: Boolean = false): Boolean {
        check(started && !closed) { "Encoder chưa sẵn sàng." }
        if (outputEnded) return true
        val current = codec ?: throw IOException("Encoder đã mất.")
        val info = MediaCodec.BufferInfo()
        var iterations = 0
        do {
            if (cancelRequested) {
                abortAfterFailure()
                throw IOException("Tác vụ mã hóa đã bị hủy.")
            }
            val index = try {
                current.dequeueOutputBuffer(info, DRAIN_TIMEOUT_US)
            } catch (failure: Exception) {
                abortAfterFailure()
                throw IOException("Không lấy được dữ liệu mã hóa.", failure)
            }
            when {
                index == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream) return false
                    iterations++
                    if (iterations > MAX_DRAIN_ITERATIONS) {
                        abortAfterFailure()
                        throw IOException("Encoder không kết thúc luồng dữ liệu đúng hạn.")
                    }
                }
                index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (trackAdded) {
                        abortAfterFailure()
                        throw IOException("Encoder thay đổi định dạng đầu ra nhiều lần.")
                    }
                    try {
                        val outputFormat = current.outputFormat
                        muxer!!.addVideoTrack(outputFormat)
                        muxer!!.start()
                        trackAdded = true
                    } catch (failure: Exception) {
                        abortAfterFailure()
                        throw IOException("Không đăng ký được định dạng video đầu ra.", failure)
                    }
                }
                index >= 0 -> {
                    val buffer = current.getOutputBuffer(index)
                    try {
                        if (buffer == null && info.size > 0) {
                            throw IOException("Encoder trả về buffer đầu ra rỗng.")
                        }
                        val isCodecConfig = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                        if (info.size > 0 && !isCodecConfig) {
                            if (!trackAdded) throw IOException("Có mẫu video trước định dạng track.")
                            muxer!!.writeVideoSample(buffer!!, info)
                        }
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputEnded = true
                        }
                    } catch (failure: Exception) {
                        abortAfterFailure()
                        if (failure is IOException) throw failure
                        throw IOException("Không ghi được mẫu video đã mã hóa.", failure)
                    } finally {
                        try {
                            current.releaseOutputBuffer(index, false)
                        } catch (_: Exception) {
                            // Codec cleanup is handled by abort/close.
                        }
                    }
                    if (outputEnded) return true
                }
            }
        } while (endOfStream)
        return outputEnded
    }

    /** Call only after EGL has submitted the final frame and swapped its buffers. */
    @Synchronized
    @Throws(IOException::class)
    fun finish(): File {
        check(started && !closed) { "Encoder chưa sẵn sàng." }
        try {
            if (cancelRequested) {
                throw IOException("Tác vụ mã hóa đã bị hủy.")
            }
            codec!!.signalEndOfInputStream()
            var loops = 0
            while (!drain(endOfStream = true)) {
                loops++
                if (loops > MAX_DRAIN_ITERATIONS) throw IOException("Không hoàn tất được luồng mã hóa.")
            }
            if (cancelRequested) throw IOException("Tác vụ mã hóa đã bị hủy.")
            val completed = muxer?.finish()
                ?: throw IOException("Không có bộ ghép MP4.")
            outputFile = completed
            closeCodecAfterSuccess()
            closed = true
            return completed
        } catch (failure: Exception) {
            abortAfterFailure()
            if (failure is IOException) throw failure
            throw IOException("Không hoàn tất được video AVC.", failure)
        }
    }

    override fun close() {
        synchronized(this) {
            if (closed) return
            closed = true
            muxer?.abort()
            muxer = null
            releaseCodec()
        }
    }

    private fun closeCodecAfterSuccess() {
        releaseCodec()
        muxer = null
    }

    private fun abortAfterFailure() {
        muxer?.abort()
        muxer = null
        releaseCodec()
        closed = true
    }

    private fun releaseCodec() {
        try {
            codec?.stop()
        } catch (_: Exception) {
            // May not have reached started state.
        }
        try {
            codec?.release()
        } catch (_: Exception) {
            // Best-effort release.
        }
        codec = null
        try {
            surface?.release()
        } catch (_: Exception) {
            // Best-effort release.
        }
        surface = null
        started = false
    }
}
