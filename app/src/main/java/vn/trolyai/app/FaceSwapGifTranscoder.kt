package vn.trolyai.app

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Movie
import android.net.Uri
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.util.UUID

/**
 * Converts an animated GIF to a bounded, silent MP4 sequence. The AI overload
 * runs AlphaFace on every composited frame before encoding, using original GIF
 * delays as variable presentation timestamps rather than resampling to CFR.
 *
 * Movie.setTime() supplies composited GIF frames (including disposal handling).
 * Palette/transparency metadata is decoded into opaque MP4 pixels.
 */
internal class FaceSwapGifTranscoder(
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

    companion object {
        private const val MAX_GIF_BYTES = 100L * 1024L * 1024L
        private const val MAX_DURATION_MS = 60_000L
        private const val MAX_FRAMES = 6_000
        private const val MAX_DIMENSION = 1280
        private const val MAX_SOURCE_PIXELS = 16_000_000L
    }

    @Volatile private var cancelRequested = false

    fun cancel() {
        cancelRequested = true
    }

    @Throws(IOException::class)
    fun transcode(uri: Uri, onProgress: (Int, Int) -> Unit = { _, _ -> }): Result =
        transcodeInternal(uri, null, emptySet(), onProgress)

    /**
     * Process every composited GIF frame through the same stateful AlphaFace
     * tracker used by MP4 video. Frame timestamps come from the original GIF
     * Graphic Control Extensions; no constant-FPS resampling is introduced.
     * This overload owns and closes frameProcessor, including on failure.
     */
    fun transcode(
        uri: Uri,
        frameProcessor: AlphaFaceVideoFrameProcessor,
        selectedTargetIndices: Set<Int>,
        onProgress: (Int, Int) -> Unit = { _, _ -> }
    ): Result {
        // Ownership transfers at method entry. Even invalid selection or any
        // preflight failure must release ONNX, Face Mesh and native resources.
        return try {
            require(selectedTargetIndices.isNotEmpty() && selectedTargetIndices.size <= 5) {
                "Chọn từ 1 đến 5 khuôn mặt đích trên khung hình GIF đầu tiên."
            }
            transcodeInternal(uri, frameProcessor, selectedTargetIndices, onProgress)
        } finally {
            frameProcessor.close()
        }
    }

    private fun transcodeInternal(
        uri: Uri,
        frameProcessor: AlphaFaceVideoFrameProcessor?,
        selectedTargetIndices: Set<Int>,
        onProgress: (Int, Int) -> Unit
    ): Result {
        if (cancelRequested) throw IOException("Đã hủy chuyển GIF trước khi bắt đầu.")
        if (!org.opencv.android.OpenCVLoader.initLocal()) {
            throw IOException("Không khởi tạo được OpenCV để chuyển khung hình GIF.")
        }
        if (!cacheDirectory.exists() && !cacheDirectory.mkdirs()) {
            throw IOException("Không tạo được vùng cache GIF.")
        }
        if (!outputDirectory.exists() && !outputDirectory.mkdirs()) {
            throw IOException("Không tạo được thư mục video GIF.")
        }
        val inputFile = File(cacheDirectory, "source_${UUID.randomUUID()}.gif")
        var outputFile: File? = null
        var encoder: FaceSwapSurfaceVideoEncoder? = null
        var renderer: FaceSwapEglRenderer? = null
        var bitmap: Bitmap? = null
        var rgba: Mat? = null
        var bgr: Mat? = null
        var completed = false
        try {
            val input = contentResolver.openInputStream(uri)
                ?: throw IOException("Không mở được tệp GIF.")
            input.use { stream ->
                FileOutputStream(inputFile).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    var total = 0L
                    while (true) {
                        if (cancelRequested) throw IOException("Đã hủy nhập GIF.")
                        val count = stream.read(buffer)
                        if (count < 0) break
                        total += count
                        if (total > MAX_GIF_BYTES) throw IOException("GIF vượt giới hạn 100 MB.")
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                }
            }
            if (inputFile.length() < 10L) throw IOException("Tệp GIF quá ngắn hoặc không hợp lệ.")
            val header = RandomAccessFile(inputFile, "r").use { file ->
                val bytes = ByteArray(10)
                file.readFully(bytes)
                val signature = String(bytes, 0, 6, Charsets.US_ASCII)
                if (signature != "GIF87a" && signature != "GIF89a") {
                    throw IOException("Tệp không có chữ ký GIF87a/GIF89a hợp lệ.")
                }
                val width = (bytes[6].toInt() and 0xff) or ((bytes[7].toInt() and 0xff) shl 8)
                val height = (bytes[8].toInt() and 0xff) or ((bytes[9].toInt() and 0xff) shl 8)
                if (width !in 2..8192 || height !in 2..8192 ||
                    width.toLong() * height.toLong() > MAX_SOURCE_PIXELS
                ) throw IOException("Kích thước GIF vượt giới hạn 16 MP.")
                width to height
            }
            val timeline = inputFile.inputStream().use { stream ->
                GifFrameTiming.parse(stream, MAX_DURATION_MS, MAX_FRAMES)
            }
            val movie = inputFile.inputStream().use { stream ->
                Movie.decodeStream(stream)
            } ?: throw IOException("Không giải mã được GIF. Hãy chọn tệp GIF hợp lệ.")
            val sourceWidth = movie.width()
            val sourceHeight = movie.height()
            val durationMs = timeline.durationMs
            if (sourceWidth != header.first || sourceHeight != header.second || sourceWidth !in 2..8192 || sourceHeight !in 2..8192) {
                throw IOException("Kích thước GIF không hợp lệ hoặc quá lớn.")
            }
            if (durationMs !in 1..MAX_DURATION_MS || timeline.frameCount !in 1..MAX_FRAMES) {
                throw IOException("GIF phải có thời lượng tối đa 60 giây và không quá 6.000 khung hình.")
            }
            val scale = minOf(1f, MAX_DIMENSION.toFloat() / maxOf(sourceWidth, sourceHeight))
            val width = ((sourceWidth * scale).toInt() / 2) * 2
            val height = ((sourceHeight * scale).toInt() / 2) * 2
            if (width < 16 || height < 16) throw IOException("GIF có độ phân giải quá nhỏ.")
            val frameCount = timeline.frameCount
            val frameRate = timeline.nominalFrameRate()
            val presentationTimesUs = timeline.presentationTimesUs()
            val bitrate = FaceSwapSurfaceVideoEncoder.recommendedBitrate(width, height, frameRate)
            encoder = FaceSwapSurfaceVideoEncoder(
                outputDirectory = outputDirectory,
                width = width,
                height = height,
                frameRate = frameRate,
                bitrate = bitrate
            )
            val inputSurface = encoder.start()
            renderer = FaceSwapEglRenderer(inputSurface, width, height)
            bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            rgba = Mat()
            bgr = Mat()
            val canvas = Canvas(bitmap!!)
            for (index in 0 until frameCount) {
                if (cancelRequested) throw IOException("Đã hủy chuyển GIF thành video.")
                val timeMs = presentationTimesUs[index] / 1_000L
                canvas.drawColor(Color.TRANSPARENT, android.graphics.PorterDuff.Mode.CLEAR)
                movie.setTime(timeMs.toInt())
                canvas.save()
                canvas.scale(width.toFloat() / sourceWidth, height.toFloat() / sourceHeight)
                movie.draw(canvas, 0f, 0f)
                canvas.restore()
                Utils.bitmapToMat(bitmap!!, rgba!!)
                Imgproc.cvtColor(rgba!!, bgr!!, Imgproc.COLOR_RGBA2BGR)
                val activeFrameProcessor = frameProcessor
                if (activeFrameProcessor != null) {
                    val frameResult = if (index == 0) {
                        activeFrameProcessor.processFirstFrame(bgr!!, selectedTargetIndices, timeMs)
                    } else {
                        activeFrameProcessor.processFrame(bgr!!, timeMs)
                    }
                    FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                        frameResult, selectedTargetIndices.size, timeMs
                    )
                }
                renderer.renderBgr(bgr!!, presentationTimesUs[index])
                encoder.drain(endOfStream = false)
                // Keep the UI below 100% until the encoder has finalized the MP4.
                onProgress(minOf(index + 1, (frameCount - 1).coerceAtLeast(0)), frameCount)
            }
            // MediaMuxer derives each sample duration from the next timestamp.
            // Submit the final composited frame once more at the GIF timeline end
            // so its own Graphic Control Extension delay is not silently lost.
            if (cancelRequested) throw IOException("Đã hủy chuyển GIF thành video.")
            renderer.renderBgr(bgr!!, timeline.terminalPresentationTimeUs())
            encoder.drain(endOfStream = false)
            renderer.closeEgl()
            outputFile = encoder.finish()
            renderer.close()
            renderer = null
            // A cancel request can arrive while the encoder is draining its EOS.
            // Do not publish a completed GIF result after cancellation.
            if (cancelRequested) {
                if (outputFile!!.exists() && !outputFile!!.delete()) {
                    throw IOException("Đã hủy GIF nhưng không xóa được video đầu ra.")
                }
                throw IOException("Đã hủy tác vụ trong khi hoàn tất video GIF.")
            }
            onProgress(frameCount, frameCount)
            completed = true
            return Result(outputFile!!, width, height, durationMs, frameRate, frameCount)
        } catch (failure: IOException) {
            throw failure
        } catch (failure: Exception) {
            throw IOException("Không thể chuyển GIF thành MP4: ${failure.message ?: "lỗi xử lý"}", failure)
        } finally {
            try { renderer?.close() } catch (_: Exception) { }
            if (!completed) try { encoder?.close() } catch (_: Exception) { }
            bitmap?.recycle()
            rgba?.release()
            bgr?.release()
            if (inputFile.exists()) inputFile.delete()
            if (!completed) outputFile?.let { if (it.exists()) it.delete() }
        }
    }
}
