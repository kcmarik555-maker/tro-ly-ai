package vn.trolyai.app

import android.media.Image
import android.media.MediaExtractor
import android.media.MediaFormat
import java.io.Closeable
import java.io.File
import java.io.IOException

/**
 * Synchronous decode -> EGL render -> AVC encode -> MP4 mux pipeline.
 * Optional source AAC passthrough is available when the caller supplies a
 * preflight-approved audio track and source duration. This is prototype wiring,
 * not a guarantee of cross-device AAC compatibility or perceptual A/V sync.
 *
 * Run process() on a dedicated worker thread. cancel() is safe from another
 * thread; it requests decoder cancellation and the worker performs cleanup.
 * The optional AI overload performs AlphaFace replacement before EGL encoding.
 * UI integration, GIF decoding, and gallery publication remain separate work.
 */
internal class FaceSwapVideoPipeline(
    private val outputDirectory: File,
    private val outputWidth: Int,
    private val outputHeight: Int,
    private val frameRate: Int,
    private val bitrate: Int,
    private val maxFrames: Int = 18_000
) : Closeable {

    data class Result(
        val outputFile: File,
        val decodedFrames: Int,
        val lastPresentationTimeUs: Long,
        val frameLimitReached: Boolean
    )

    @Volatile private var cancelRequested = false
    @Volatile private var activeDecoder: FaceSwapVideoDecoder? = null
    @Volatile private var activeEncoder: FaceSwapSurfaceVideoEncoder? = null
    @Volatile private var running = false
    @Volatile private var closed = false

    init {
        require(maxFrames in 1..18_000)
    }

    /** Request cancellation. The processing thread owns and releases codec/EGL resources. */
    fun cancel() {
        cancelRequested = true
        activeDecoder?.cancel()
        activeEncoder?.requestCancel()
    }

    /**
     * Process an importer request without allowing an ineligible source audio
     * track to be silently dropped. The caller must obtain explicit user
     * consent for a video-only export when the source contains unsupported
     * audio; this overload deliberately refuses that case.
     */
    @Throws(IOException::class)
    fun process(request: FaceSwapVideoImporter.Request): Result =
        processInternal(request, frameProcessor = null, selectedTargetIndices = emptySet())

    /**
     * Full AI path: decode YUV -> BGR -> AlphaFace tracking/swap -> RGB EGL upload
     * -> hardware AVC encoder. The processor is closed by this pipeline.
     */
    @Throws(IOException::class)
    fun process(
        request: FaceSwapVideoImporter.Request,
        frameProcessor: AlphaFaceVideoFrameProcessor,
        selectedTargetIndices: Set<Int>,
        onProgress: (Int) -> Unit = {}
    ): Result {
        // Ownership transfers to this pipeline at method entry. Preflight can
        // reject unsupported audio or malformed metadata before the lower-level
        // processing try/finally is reached, so close the AI sessions here too.
        // AlphaFaceVideoFrameProcessor.close() is idempotent; the normal
        // processing path may already have closed it during its own cleanup.
        try {
            require(selectedTargetIndices.isNotEmpty()) {
                "Cần chọn ít nhất một khuôn mặt đích."
            }
            return processInternal(request, frameProcessor, selectedTargetIndices, onProgress)
        } catch (failure: Throwable) {
            try {
                frameProcessor.close()
            } catch (cleanupFailure: Throwable) {
                if (cleanupFailure !== failure) failure.addSuppressed(cleanupFailure)
            }
            throw failure
        }
    }

    private fun processInternal(
        request: FaceSwapVideoImporter.Request,
        frameProcessor: AlphaFaceVideoFrameProcessor?,
        selectedTargetIndices: Set<Int>,
        onProgress: (Int) -> Unit = {}
    ): Result {
        if (request.audioMime != null && !request.audioPassthroughCandidate) {
            throw IOException(
                "Video có track âm thanh không thuộc nhóm AAC được hỗ trợ; " +
                    "cần thông báo và xin xác nhận xuất video không âm thanh."
            )
        }
        if (request.audioPassthroughCandidate && request.audioTrackIndex == null) {
            throw IOException("Thông tin track AAC nguồn không đầy đủ.")
        }
        val audioDurationUs = if (request.audioPassthroughCandidate) {
            try {
                Math.multiplyExact(request.durationMs, 1_000L)
            } catch (_: ArithmeticException) {
                throw IOException("Thời lượng video vượt giới hạn timestamp âm thanh.")
            }
        } else null
        return process(
            videoPath = request.targetVideoPath,
            sourceRotationDegrees = request.rotationDegrees,
            audioTrackIndex = if (request.audioPassthroughCandidate) request.audioTrackIndex else null,
            audioDurationUs = audioDurationUs,
            frameProcessor = frameProcessor,
            selectedTargetIndices = selectedTargetIndices,
            progressDurationUs = Math.multiplyExact(request.durationMs, 1_000L),
            onProgress = onProgress
        )
    }

    /**
     * Process one imported MP4. Invoke on a dedicated background thread.
     * If both audio arguments are supplied, eligible source AAC samples are
     * copied without decoding; otherwise the output contains video only.
     * The caller is responsible for importer preflight and user-facing policy.
     */
    @Synchronized
    @Throws(IOException::class)
    fun process(
        videoPath: String,
        sourceRotationDegrees: Int = 0,
        audioTrackIndex: Int? = null,
        audioDurationUs: Long? = null,
        frameProcessor: AlphaFaceVideoFrameProcessor? = null,
        selectedTargetIndices: Set<Int> = emptySet(),
        progressDurationUs: Long? = null,
        onProgress: (Int) -> Unit = {}
    ): Result {
        check(!closed && !running) { "Pipeline đã đóng hoặc đang chạy." }
        if (cancelRequested) throw IOException("Tác vụ đã bị hủy trước khi bắt đầu.")
        require(sourceRotationDegrees in setOf(0, 90, 180, 270))
        require((audioTrackIndex == null) == (audioDurationUs == null)) {
            "Cần cung cấp đồng thời track âm thanh và thời lượng video."
        }
        require(audioDurationUs == null || audioDurationUs > 0L)
        require(progressDurationUs == null || progressDurationUs > 0L)
        require(frameProcessor == null || selectedTargetIndices.isNotEmpty()) {
            "Cần chọn khuôn mặt đích trước khi chạy AlphaFace video."
        }
        require(frameProcessor != null || selectedTargetIndices.isEmpty()) {
            "Không thể truyền lựa chọn khuôn mặt khi chưa có bộ xử lý AI."
        }
        running = true

        var decoder: FaceSwapVideoDecoder? = null
        var encoder: FaceSwapSurfaceVideoEncoder? = null
        var renderer: FaceSwapEglRenderer? = null
        var audioReader: FaceSwapAudioPassthroughReader? = null
        var audioSamplesWritten = 0L
        var decodeFirstFramePending = true
        var aiFirstFramePending = true
        var lastProgressPercent = -1
        var outputFile: File? = null
        var completed = false
        try {
            val sourceFile = File(videoPath)
            if (!sourceFile.isFile || !sourceFile.canRead() || sourceFile.length() <= 0L) {
                throw IOException("Không thể đọc tệp video đầu vào.")
            }

            val rotated = sourceRotationDegrees == 90 || sourceRotationDegrees == 270
            val targetWidth = if (rotated) outputHeight else outputWidth
            val targetHeight = if (rotated) outputWidth else outputHeight

            val sourceColorProfile = readSourceColorProfile(videoPath)

            val audioFormat = if (audioTrackIndex != null) {
                val reader = FaceSwapAudioPassthroughReader(videoPath, audioTrackIndex)
                audioReader = reader
                val openedFormat = reader.open()
                if (cancelRequested) {
                    throw IOException("Tác vụ xử lý video đã bị hủy.")
                }
                openedFormat
            } else null

            encoder = FaceSwapSurfaceVideoEncoder(
                outputDirectory = outputDirectory,
                width = targetWidth,
                height = targetHeight,
                frameRate = frameRate,
                bitrate = bitrate,
                rotationDegrees = 0,
                audioTrackFormat = audioFormat,
                colorProfile = sourceColorProfile
            )
            activeEncoder = encoder
            if (cancelRequested) encoder.requestCancel()
            val inputSurface = encoder.start()
            if (cancelRequested) {
                throw IOException("Tác vụ xử lý video đã bị hủy.")
            }
            renderer = FaceSwapEglRenderer(inputSurface, targetWidth, targetHeight)
            if (cancelRequested) {
                throw IOException("Tác vụ xử lý video đã bị hủy.")
            }

            decoder = FaceSwapVideoDecoder()
            activeDecoder = decoder
            if (cancelRequested) decoder.cancel()

            val decodeResult = decoder.decode(
                videoPath = videoPath,
                maxFrames = maxFrames,
                rotationDegrees = sourceRotationDegrees,
                consumer = object : FaceSwapVideoDecoder.FrameConsumer {
                    override fun onFrame(image: Image, info: FaceSwapVideoDecoder.FrameInfo): Boolean {
                        if (cancelRequested) return false
                        // The importer duration is a track duration, not an absolute
                        // presentation timestamp. Until source edit-list/timeline
                        // offsets are modeled explicitly, AAC passthrough is safe
                        // only when the decoded video timeline begins at zero.
                        if (audioReader != null && decodeFirstFramePending) {
                            if (info.presentationTimeUs != 0L) {
                                throw IOException(
                                    "Video có timestamp bắt đầu khác 0; chưa thể bảo đảm đồng bộ AAC."
                                )
                            }
                            decodeFirstFramePending = false
                        }
                        val activeRenderer = renderer
                            ?: throw IOException("EGL renderer không còn sẵn sàng.")
                        val activeFrameProcessor = frameProcessor
                        if (activeFrameProcessor == null) {
                            activeRenderer.render(image, info.presentationTimeUs, info.rotationDegrees, info.colorProfile)
                        } else {
                            val frameBgr = FaceSwapYuv420Converter.toBgr(image, info.colorProfile)
                            try {
                                val frameResult = if (aiFirstFramePending) {
                                    aiFirstFramePending = false
                                    activeFrameProcessor.processFirstFrame(
                                        frameBgr, selectedTargetIndices, info.presentationTimeUs / 1_000L
                                    )
                                } else {
                                    activeFrameProcessor.processFrame(frameBgr, info.presentationTimeUs / 1_000L)
                                }
                                FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                                    frameResult, selectedTargetIndices.size,
                                    info.presentationTimeUs / 1_000L
                                )
                                activeRenderer.renderBgr(frameBgr, info.presentationTimeUs, info.rotationDegrees)
                            } finally {
                                frameBgr.release()
                            }
                        }
                        val activeEncoder = encoder
                            ?: throw IOException("Encoder không còn sẵn sàng.")
                        activeEncoder.drain(endOfStream = false)
                        val progressDuration = progressDurationUs
                        if (progressDuration != null) {
                            val percent = ((info.presentationTimeUs.coerceAtLeast(0L) * 100L) /
                                progressDuration).toInt().coerceIn(0, 99)
                            if (percent > lastProgressPercent) {
                                lastProgressPercent = percent
                                onProgress(percent)
                            }
                        }
                        val activeAudioReader = audioReader
                        if (activeAudioReader != null) {
                            val frameTimeUs = info.presentationTimeUs
                            while (true) {
                                val sample = activeAudioReader.readNext(frameTimeUs) ?: break
                                activeEncoder.writeAudioSample(sample.data, sample.info)
                                audioSamplesWritten++
                                activeAudioReader.advance()
                            }
                        }
                        return !cancelRequested
                    }
                }
            )

            if (decodeResult.cancelled || cancelRequested) {
                throw IOException("Tác vụ xử lý video đã bị hủy.")
            }
            if (decodeResult.decodedFrames <= 0) {
                throw IOException("Không có khung hình video để xuất.")
            }
            if (decodeResult.frameLimitReached) {
                throw IOException("Video vượt giới hạn số khung hình; đã hủy để tránh xuất tệp bị cắt cụt.")
            }

            // Flush any remaining audio samples through the imported video's
            // declared duration. Audio timestamps are still validated by the
            // reader and muxer on a per-track basis.
            val activeAudioReader = audioReader
            if (activeAudioReader != null) {
                val activeEncoder = encoder ?: throw IOException("Encoder không còn sẵn sàng.")
                val durationUs = audioDurationUs
                    ?: throw IOException("Thiếu thời lượng video cho track âm thanh.")
                while (true) {
                    val sample = activeAudioReader.readNext(durationUs) ?: break
                    activeEncoder.writeAudioSample(sample.data, sample.info)
                    audioSamplesWritten++
                    activeAudioReader.advance()
                }
            }

            if (audioReader != null && audioSamplesWritten == 0L) {
                throw IOException(
                    "Track AAC không có mẫu nào trong khoảng thời lượng video; " +
                        "không thể xuất bản MP4 có âm thanh."
                )
            }

            // A source AAC track may legitimately start after video time zero
            // or end before the video duration. Keep its original timestamps;
            // do not synthesize silence or stretch the track to fill the video.

            // Disconnect EGL first, but retain the Java input Surface until
            // the encoder has received EOS and drained its final output buffers.
            val activeRenderer = renderer ?: throw IOException("EGL renderer không còn sẵn sàng.")
            activeRenderer.closeEgl()
            val activeEncoder = encoder ?: throw IOException("Encoder không còn sẵn sàng.")
            val output = activeEncoder.finish()
            outputFile = output
            activeRenderer.close()
            renderer = null
            // finish() makes the MP4 durable; if cancellation arrived during
            // final muxer shutdown, do not report or retain that late result.
            if (cancelRequested) {
                if (output.exists() && !output.delete()) {
                    throw IOException("Đã hủy tác vụ nhưng không xóa được video đầu ra.")
                }
                throw IOException("Tác vụ đã bị hủy trong khi hoàn tất video.")
            }
            if (progressDurationUs != null && lastProgressPercent < 100) {
                onProgress(100)
                lastProgressPercent = 100
            }
            completed = true
            return Result(
                outputFile = output,
                decodedFrames = decodeResult.decodedFrames,
                lastPresentationTimeUs = decodeResult.lastPresentationTimeUs,
                frameLimitReached = decodeResult.frameLimitReached
            )
        } catch (failure: IOException) {
            throw failure
        } catch (failure: Exception) {
            throw IOException("Pipeline video thất bại: ${failure.message ?: "lỗi xử lý"}", failure)
        } finally {
            activeDecoder = null
            activeEncoder = null
            try { audioReader?.close() } catch (_: Exception) { }
            audioReader = null
            try { frameProcessor?.close() } catch (_: Exception) { }
            try { renderer?.close() } catch (_: Exception) { }
            if (!completed) {
                try { encoder?.close() } catch (_: Exception) { }
                // finish() closes the encoder, so close() alone cannot remove a
                // finalized MP4 if a later renderer/progress step fails.
                outputFile?.let { file ->
                    if (file.exists()) file.delete()
                }
            }
            running = false
        }
    }

    private fun readSourceColorProfile(videoPath: String): FaceSwapColorProfile? {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(videoPath)
            for (trackIndex in 0 until extractor.trackCount) {
                val format = extractor.getTrackFormat(trackIndex)
                val mime = format.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/")) {
                    val transfer = if (format.containsKey(MediaFormat.KEY_COLOR_TRANSFER)) {
                        format.getInteger(MediaFormat.KEY_COLOR_TRANSFER)
                    } else null
                    if (transfer == MediaFormat.COLOR_TRANSFER_ST2084 ||
                        transfer == MediaFormat.COLOR_TRANSFER_HLG
                    ) {
                        throw IOException("Video HDR (PQ/HLG) chưa được hỗ trợ; cần bộ chuyển đổi tone-mapping HDR chuyên dụng.")
                    }
                    return FaceSwapColorProfile.fromFormat(format)
                }
            }
            return null
        } catch (failure: Exception) {
            if (failure is IOException) throw failure
            throw IOException("Không đọc được metadata màu của video nguồn.", failure)
        } finally {
            try { extractor.release() } catch (_: Exception) { }
        }
    }

    override fun close() {
        closed = true
        cancel()
    }
}
