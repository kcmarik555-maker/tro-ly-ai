package vn.trolyai.app

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.Image
import java.io.File
import java.io.IOException

/**
 * Bounded, synchronous video-frame decoder for the future Face Swap pipeline.
 *
 * Frames are delivered one at a time as YUV Image objects. The consumer must
 * finish reading the image before returning; this class closes it and releases
 * the codec output buffer immediately afterwards. No frame queue or bitmap
 * accumulation is created here.
 *
 * This class decodes frames only. It does not run face detection/inference,
 * encode output, or mux audio.
 */
internal class FaceSwapVideoDecoder {

    data class FrameInfo(
        val presentationTimeUs: Long,
        val width: Int,
        val height: Int,
        /** Rotation metadata from the imported source; pixels are not rotated here. */
        val rotationDegrees: Int,
        /** Color metadata reported by the decoder output format; null means unspecified. */
        val colorProfile: FaceSwapColorProfile?
    )

    interface FrameConsumer {
        /** Return false to stop decoding. The Image is valid only during this call. */
        fun onFrame(image: Image, info: FrameInfo): Boolean
    }

    data class DecodeResult(
        val decodedFrames: Int,
        val lastPresentationTimeUs: Long,
        val cancelled: Boolean,
        val frameLimitReached: Boolean
    )

    companion object {
        private const val DEQUEUE_TIMEOUT_US = 10_000L
        private const val MAX_DECODED_FRAMES = 18_000 // 10 min at 30 fps
        private const val MAX_NO_PROGRESS_LOOPS = 500
        private const val MAX_FRAME_PIXELS = 8_000_000L
    }

    @Volatile
    private var cancelled = false

    fun cancel() {
        cancelled = true
    }

    /**
     * Prepare this decoder for a new job. Call only while decode() is not running.
     * A cancel request made before decode() starts is intentionally preserved.
     */
    fun resetCancellation() {
        cancelled = false
    }

    @Throws(IOException::class)
    fun decode(
        videoPath: String,
        consumer: FrameConsumer,
        maxFrames: Int = MAX_DECODED_FRAMES,
        rotationDegrees: Int = 0
    ): DecodeResult {
        // Do not clear cancellation here: cancel() may have been requested just
        // before this method starts. The owner explicitly resets between jobs.
        val file = File(videoPath)
        if (!file.isFile || !file.canRead() || file.length() <= 0L) {
            throw IOException("Không thể đọc tệp video đầu vào.")
        }
        if (maxFrames !in 1..MAX_DECODED_FRAMES) {
            throw IllegalArgumentException("Giới hạn số khung hình không hợp lệ.")
        }
        if (rotationDegrees !in setOf(0, 90, 180, 270)) {
            throw IllegalArgumentException("Thông tin xoay video không hợp lệ.")
        }
        // Honor a cancellation that arrived before decode() was entered without
        // opening the media source or allocating a hardware codec.
        if (cancelled) {
            return DecodeResult(0, 0L, cancelled = true, frameLimitReached = false)
        }

        val extractor = MediaExtractor()
        var decoder: MediaCodec? = null
        var frameCount = 0
        var lastPtsUs = -1L
        var inputEnded = false
        var outputEnded = false
        var frameLimitReached = false
        var noProgressLoops = 0
        var outputColorProfile: FaceSwapColorProfile? = null

        try {
            extractor.setDataSource(file.absolutePath)
            var videoTrackIndex = -1
            var videoMime: String? = null
            for (track in 0 until extractor.trackCount) {
                val format = extractor.getTrackFormat(track)
                val mime = format.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/")) {
                    extractor.selectTrack(track)
                    videoTrackIndex = track
                    videoMime = mime
                    break
                }
            }
            if (videoTrackIndex < 0) throw IOException("Video không có track hình ảnh.")
            val mime = videoMime ?: throw IOException("Không xác định được codec video.")
            val selectedFormat = extractor.getTrackFormat(videoTrackIndex)
            outputColorProfile = FaceSwapColorProfile.fromFormat(selectedFormat)
            val codedWidth = if (selectedFormat.containsKey(MediaFormat.KEY_WIDTH)) {
                selectedFormat.getInteger(MediaFormat.KEY_WIDTH)
            } else 0
            val codedHeight = if (selectedFormat.containsKey(MediaFormat.KEY_HEIGHT)) {
                selectedFormat.getInteger(MediaFormat.KEY_HEIGHT)
            } else 0
            val rotated = rotationDegrees == 90 || rotationDegrees == 270
            val displayWidth = if (rotated) codedHeight else codedWidth
            val displayHeight = if (rotated) codedWidth else codedHeight
            // A portrait stream may have a coded height above 2160 and
            // still fit the display limit after its rotation metadata is applied.
            if (codedWidth <= 0 || codedHeight <= 0 ||
                codedWidth > 3840 || codedHeight > 3840 ||
                displayWidth <= 0 || displayHeight <= 0 ||
                displayWidth > 3840 || displayHeight > 2160 ||
                displayWidth.toLong() * displayHeight.toLong() > MAX_FRAME_PIXELS
            ) {
                throw IOException("Kích thước khung hình gốc hoặc hiển thị video vượt giới hạn 4K hoặc 8 megapixel.")
            }

            val codecCandidates = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.filter { info ->
                if (!info.isEncoder && info.supportedTypes.any { it.equals(mime, ignoreCase = true) }) {
                    try {
                        info.getCapabilitiesForType(mime).colorFormats.contains(
                            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
                        )
                    } catch (_: Exception) {
                        false
                    }
                } else false
            }
            if (codecCandidates.isEmpty()) {
                throw IOException("Thiết bị không có bộ giải mã $mime hỗ trợ xuất khung hình YUV.")
            }

            // Codec capability declarations are not a guarantee that a particular
            // device/stream can be configured. Try each compatible decoder with a
            // fresh track format, and release every failed instance before retrying.
            var lastCodecFailure: Exception? = null
            for (codecInfo in codecCandidates) {
                if (cancelled) break
                var candidate: MediaCodec? = null
                var candidateStarted = false
                try {
                    val candidateFormat = extractor.getTrackFormat(videoTrackIndex)
                    candidateFormat.setInteger(
                        MediaFormat.KEY_COLOR_FORMAT,
                        MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
                    )
                    candidate = MediaCodec.createByCodecName(codecInfo.name)
                    if (cancelled) {
                        candidate.release()
                        candidate = null
                        break
                    }
                    candidate.configure(candidateFormat, null, null, 0)
                    if (cancelled) {
                        candidate.release()
                        candidate = null
                        break
                    }
                    candidate.start()
                    candidateStarted = true
                    if (cancelled) {
                        try {
                            candidate.stop()
                        } catch (_: Exception) {
                            // A started codec may reject stop() during cancellation.
                        }
                        candidate.release()
                        candidate = null
                        break
                    }
                    decoder = candidate
                    break
                } catch (failure: Exception) {
                    lastCodecFailure = failure
                    try {
                        if (candidateStarted) candidate?.stop()
                    } catch (_: Exception) {
                        // A partially started codec may reject stop().
                    }
                    try {
                        candidate?.release()
                    } catch (_: Exception) {
                        // Continue to the next advertised compatible decoder.
                    }
                    if (cancelled) break
                }
            }
            if (cancelled) {
                return DecodeResult(0, 0L, cancelled = true, frameLimitReached = false)
            }
            if (decoder == null) {
                throw IOException(
                    "Không thể khởi tạo decoder YUV cho $mime: ${lastCodecFailure?.message ?: "không rõ nguyên nhân"}",
                    lastCodecFailure
                )
            }

            // Decode one frame beyond the requested cap only as a probe. This
            // distinguishes an exactly-at-limit video from a truncated export.
            while (!outputEnded && !cancelled && frameCount <= maxFrames) {
                var madeProgress = false

                if (!inputEnded) {
                    val inputIndex = decoder.dequeueInputBuffer(DEQUEUE_TIMEOUT_US)
                    if (inputIndex >= 0) {
                        val inputBuffer = decoder.getInputBuffer(inputIndex)
                            ?: throw IOException("Không lấy được vùng đệm đầu vào của decoder.")
                        inputBuffer.clear()
                        val sampleSize = extractor.readSampleData(inputBuffer, 0)
                        if (sampleSize < 0) {
                            decoder.queueInputBuffer(
                                inputIndex, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            inputEnded = true
                        } else {
                            if (sampleSize == 0) {
                                throw IOException("Mẫu video đầu vào rỗng.")
                            }
                            val sampleFlags = extractor.sampleFlags
                            if ((sampleFlags and MediaExtractor.SAMPLE_FLAG_ENCRYPTED) != 0) {
                                throw IOException("Không hỗ trợ giải mã track video được mã hóa.")
                            }
                            if ((sampleFlags and MediaExtractor.SAMPLE_FLAG_PARTIAL_FRAME) != 0) {
                                throw IOException("Không hỗ trợ mẫu video chỉ chứa một phần khung hình.")
                            }
                            val pts = extractor.sampleTime
                            if (pts < 0L) {
                                throw IOException("Timestamp mẫu video đầu vào không hợp lệ.")
                            }
                            // Extractor flags are not codec input flags. In
                            // particular, never forward PARTIAL_FRAME (0x4),
                            // which has a different meaning to MediaCodec.
                            decoder.queueInputBuffer(inputIndex, 0, sampleSize, pts, 0)
                            extractor.advance()
                        }
                        madeProgress = true
                    }
                }

                val info = MediaCodec.BufferInfo()
                val outputIndex = decoder.dequeueOutputBuffer(info, DEQUEUE_TIMEOUT_US)
                when {
                    outputIndex >= 0 -> {
                        madeProgress = true
                        try {
                            if (info.size > 0 && frameCount == maxFrames) {
                                frameLimitReached = true
                            } else if (info.size > 0) {
                                if (info.presentationTimeUs < 0L ||
                                    (frameCount > 0 && info.presentationTimeUs <= lastPtsUs)
                                ) {
                                    throw IOException("Timestamp khung hình không tăng đơn điệu.")
                                }
                                val image = decoder.getOutputImage(outputIndex)
                                    ?: throw IOException("Decoder không cung cấp ảnh YUV cho khung hình.")
                                try {
                                    val frameInfo = FrameInfo(
                                        presentationTimeUs = info.presentationTimeUs,
                                        width = image.width,
                                        height = image.height,
                                        rotationDegrees = rotationDegrees,
                                        colorProfile = outputColorProfile
                                    )
                                    if (!consumer.onFrame(image, frameInfo)) {
                                        cancelled = true
                                    }
                                    frameCount++
                                    lastPtsUs = info.presentationTimeUs
                                } finally {
                                    image.close()
                                }
                            }
                            if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                outputEnded = true
                            }
                        } finally {
                            decoder.releaseOutputBuffer(outputIndex, false)
                        }
                    }
                    outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        // Decoder output format may refine or add color metadata.
                        // Keep the last explicit profile; absent keys do not erase it.
                        outputColorProfile = outputColorProfile
                            ?: FaceSwapColorProfile.fromFormat(decoder.outputFormat)
                        // Do not reject based only on KEY_COLOR_FORMAT here.
                        // Android's getOutputImage() is the authoritative check:
                        // some codecs expose an Image even when the reported
                        // color-format integer differs across implementations.
                        madeProgress = true
                    }
                    outputIndex == MediaCodec.INFO_OUTPUT_BUFFERS_CHANGED -> madeProgress = true
                }

                if (frameLimitReached) break

                if (madeProgress) {
                    noProgressLoops = 0
                } else {
                    noProgressLoops++
                    if (noProgressLoops > MAX_NO_PROGRESS_LOOPS) {
                        throw IOException("Decoder không tiến triển; đã dừng để tránh treo tác vụ.")
                    }
                }
            }

            if (frameCount == 0 && !cancelled) {
                throw IOException("Không giải mã được khung hình video nào.")
            }
            return DecodeResult(frameCount, lastPtsUs, cancelled, frameLimitReached && !cancelled)
        } catch (failure: IOException) {
            throw failure
        } catch (failure: Exception) {
            throw IOException("Giải mã video thất bại: ${failure.message ?: "lỗi codec"}", failure)
        } finally {
            try {
                decoder?.stop()
            } catch (_: Exception) {
                // Codec may not have reached the started state.
            }
            try {
                decoder?.release()
            } catch (_: Exception) {
                // Best-effort release after codec errors.
            }
            try {
                extractor.release()
            } catch (_: Exception) {
                // Preserve the original decode failure/result if cleanup also fails.
            }
        }
    }
}
