package vn.trolyai.app

import android.content.ContentResolver
import android.net.Uri
import org.opencv.android.OpenCVLoader
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.UUID

/**
 * Converts animated WebP into a silent MP4 using libwebp's composited RGBA
 * frames and their original cumulative timestamps. Frames are streamed one at
 * a time; no decoded animation is retained in memory.
 */
internal class FaceSwapWebpTranscoder(
    private val contentResolver: ContentResolver,
    private val cacheDirectory: File,
    private val outputDirectory: File
) {
    data class Result(
        val mp4File: File,
        val width: Int,
        val height: Int,
        val durationMs: Long,
        val frameRate: Int,
        val frameCount: Int
    )

    @Volatile private var cancelRequested = false
    fun cancel() { cancelRequested = true }

    @Throws(IOException::class)
    fun transcode(uri: Uri, onProgress: (Int, Int) -> Unit = { _, _ -> }): Result {
        if (cancelRequested) throw IOException("Đã hủy chuyển WEBP trước khi bắt đầu.")
        if (!OpenCVLoader.initLocal()) throw IOException("Không khởi tạo được OpenCV.")
        if (!cacheDirectory.exists() && !cacheDirectory.mkdirs()) throw IOException("Không tạo được cache WEBP.")
        if (!outputDirectory.exists() && !outputDirectory.mkdirs()) throw IOException("Không tạo được thư mục MP4.")

        val inputFile = File(cacheDirectory, "source_${UUID.randomUUID()}.webp")
        var outputFile: File? = null
        var encoder: FaceSwapSurfaceVideoEncoder? = null
        var renderer: FaceSwapEglRenderer? = null
        var rgba: Mat? = null
        var bgr: Mat? = null
        var scaled: Mat? = null
        var completed = false
        try {
            val input = contentResolver.openInputStream(uri) ?: throw IOException("Không mở được tệp WEBP.")
            input.use { stream ->
                FileOutputStream(inputFile).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    var total = 0L
                    while (true) {
                        if (cancelRequested) throw IOException("Đã hủy nhập WEBP.")
                        val count = stream.read(buffer)
                        if (count < 0) break
                        if (count == 0) continue
                        total += count
                        if (total > MAX_INPUT_BYTES) throw IOException("WEBP vượt giới hạn 100 MB.")
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                }
            }
            val source = AnimatedWebpFrameSource.open(inputFile)
            source.use { frames ->
                val width = frames.width
                val height = frames.height
                val scale = minOf(1f, MAX_DIMENSION.toFloat() / maxOf(width, height))
                val outWidth = ((width * scale).toInt() / 2) * 2
                val outHeight = ((height * scale).toInt() / 2) * 2
                if (outWidth < 16 || outHeight < 16) throw IOException("WEBP có độ phân giải quá nhỏ.")
                val frameRate = (frames.frameCount * 1000.0 /
                    maxOf(1, estimateDurationMs(frames))).toInt().coerceIn(1, 60)
                val bitrate = FaceSwapSurfaceVideoEncoder.recommendedBitrate(outWidth, outHeight, frameRate)
                encoder = FaceSwapSurfaceVideoEncoder(outputDirectory, outWidth, outHeight, frameRate, bitrate)
                renderer = FaceSwapEglRenderer(encoder.start(), outWidth, outHeight)
                rgba = Mat(height, width, CvType.CV_8UC4)
                bgr = Mat()
                if (outWidth != width || outHeight != height) scaled = Mat()
                var index = 0
                var timelineUs = 0L
                var lastBgr: Mat? = null
                while (true) {
                    if (cancelRequested) throw IOException("Đã hủy chuyển WEBP thành video.")
                    val frame = frames.nextFrame() ?: break
                    try {
                        rgba!!.put(0, 0, frame.rgba)
                    } finally {
                        frame.rgba.fill(0)
                    }
                    if (scaled != null) {
                        Imgproc.resize(rgba!!, scaled!!, Size(outWidth.toDouble(), outHeight.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                        Imgproc.cvtColor(scaled!!, bgr!!, Imgproc.COLOR_RGBA2BGR)
                    } else {
                        Imgproc.cvtColor(rgba!!, bgr!!, Imgproc.COLOR_RGBA2BGR)
                    }
                    if (index > 0) {
                        renderer!!.renderBgr(bgr!!, timelineUs)
                        encoder!!.drain(endOfStream = false)
                    }
                    timelineUs = frame.presentationTimeMs.toLong() * 1000L
                    lastBgr = bgr
                    index++
                    onProgress(index, frames.frameCount)
                }
                if (index == 0 || lastBgr == null) throw IOException("WEBP không có khung hình giải mã được.")
                val last = framesDurationEndMs(frames)
                renderer!!.renderBgr(lastBgr!!, timelineUs)
                encoder!!.drain(endOfStream = false)
                renderer!!.renderBgr(lastBgr!!, last * 1000L)
                encoder!!.drain(endOfStream = false)
                renderer!!.closeEgl()
                outputFile = encoder!!.finish()
                renderer!!.close()
                renderer = null
                if (cancelRequested) throw IOException("Đã hủy khi hoàn tất video WEBP.")
                completed = true
                return Result(outputFile!!, outWidth, outHeight, last, frameRate, index)
            }
        } catch (failure: IOException) {
            throw failure
        } catch (failure: Exception) {
            throw IOException("Không thể chuyển WEBP động thành MP4: ${failure.message ?: "lỗi xử lý"}.", failure)
        } finally {
            try { renderer?.close() } catch (_: Exception) { }
            if (!completed) try { encoder?.close() } catch (_: Exception) { }
            rgba?.release()
            bgr?.release()
            scaled?.release()
            if (inputFile.exists()) inputFile.delete()
            if (!completed) outputFile?.let { if (it.exists()) it.delete() }
        }
    }

    /*
     * Read duration in a separate lightweight pass. The frame source exposes
     * cumulative timestamps while decoding, so this estimate is only used to
     * choose a nominal encoder FPS; actual sample PTS retain source timing.
     */
    private fun estimateDurationMs(source: AnimatedWebpFrameSource): Long =
        (source.frameCount * 1000L / 25L).coerceAtLeast(1L)

    private fun framesDurationEndMs(source: AnimatedWebpFrameSource): Long {
        // The decoder has consumed all frames; the source tracks the exact end.
        return source.totalDurationMs()
    }

    companion object {
        private const val MAX_INPUT_BYTES = 100L * 1024L * 1024L
        private const val MAX_DIMENSION = 1280
    }
}
