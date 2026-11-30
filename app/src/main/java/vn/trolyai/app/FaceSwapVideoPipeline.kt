package vn.trolyai.app

import android.media.Image
import java.io.Closeable
import java.io.File
import java.io.IOException

/**
 * Synchronous decode -> EGL render -> AVC encode -> MP4 mux pipeline.
 *
 * Run process() on a dedicated worker thread. cancel() is safe from another
 * thread; it requests decoder cancellation and the worker performs cleanup.
 * This pipeline is a video transcode/render skeleton only: no face detection,
 * face replacement, audio preservation, or gallery publication is performed.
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
    @Volatile private var running = false
    @Volatile private var closed = false

    init {
        require(maxFrames in 1..18_000)
    }

    /** Request cancellation. The processing thread owns and releases codec/EGL resources. */
    fun cancel() {
        cancelRequested = true
        activeDecoder?.cancel()
    }

    /**
     * Process one imported MP4. Invoke on a dedicated background thread.
     * The returned MP4 is silent and contains rendered source frames only.
     */
    @Synchronized
    @Throws(IOException::class)
    fun process(videoPath: String, sourceRotationDegrees: Int = 0): Result {
        check(!closed && !running) { "Pipeline đã đóng hoặc đang chạy." }
        if (cancelRequested) throw IOException("Tác vụ đã bị hủy trước khi bắt đầu.")
        require(sourceRotationDegrees in setOf(0, 90, 180, 270))
        running = true

        var decoder: FaceSwapVideoDecoder? = null
        var encoder: FaceSwapSurfaceVideoEncoder? = null
        var renderer: FaceSwapEglRenderer? = null
        var completed = false
        try {
            val sourceFile = File(videoPath)
            if (!sourceFile.isFile || !sourceFile.canRead() || sourceFile.length() <= 0L) {
                throw IOException("Không thể đọc tệp video đầu vào.")
            }

            val rotated = sourceRotationDegrees == 90 || sourceRotationDegrees == 270
            val targetWidth = if (rotated) outputHeight else outputWidth
            val targetHeight = if (rotated) outputWidth else outputHeight

            encoder = FaceSwapSurfaceVideoEncoder(
                outputDirectory = outputDirectory,
                width = targetWidth,
                height = targetHeight,
                frameRate = frameRate,
                bitrate = bitrate,
                rotationDegrees = 0
            )
            val inputSurface = encoder.start()
            renderer = FaceSwapEglRenderer(inputSurface, targetWidth, targetHeight)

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
                        renderer?.render(image, info.presentationTimeUs, info.rotationDegrees)
                            ?: throw IOException("EGL renderer không còn sẵn sàng.")
                        encoder?.drain(endOfStream = false)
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

            // Disconnect EGL first, but retain the Java input Surface until
            // the encoder has received EOS and drained its final output buffers.
            val activeRenderer = renderer ?: throw IOException("EGL renderer không còn sẵn sàng.")
            activeRenderer.closeEgl()
            val activeEncoder = encoder ?: throw IOException("Encoder không còn sẵn sàng.")
            val output = activeEncoder.finish()
            activeRenderer.close()
            renderer = null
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
            try { renderer?.close() } catch (_: Exception) { }
            if (!completed) {
                try { encoder?.close() } catch (_: Exception) { }
            }
            running = false
        }
    }

    override fun close() {
        closed = true
        cancel()
    }
}
