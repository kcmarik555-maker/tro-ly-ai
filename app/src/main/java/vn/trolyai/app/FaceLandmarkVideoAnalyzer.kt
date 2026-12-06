package vn.trolyai.app

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.RandomAccessFile
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

/**
 * Timestamped multi-face Face Mesh extraction for decoded video frames.
 * The caller owns timestamp monotonicity and must pass presentation time in ms.
 */
internal class FaceLandmarkVideoAnalyzer(
    context: Context,
    modelFile: File,
    private val maxFaces: Int = 5
) : AutoCloseable {
    data class FaceGeometry(
        val bounds: FloatArray,
        val landmarks: List<FaceLandmarkAnalyzer.Point>
    )

    private val modelBuffer = run {
        require(modelFile.isFile && modelFile.length() > 0L) {
            "Chưa có mô hình Face Landmarker."
        }
        RandomAccessFile(modelFile, "r").use { file ->
            file.channel.map(FileChannel.MapMode.READ_ONLY, 0L, file.length())
        }
    }
    private val landmarker: FaceLandmarker
    private val timestampSequencer = MediaPipeTimestampSequencer()
    private var closed = false

    // Reuse native image buffers and the Android bitmap across sequential frames.
    // analyze() and close() are synchronized, so these buffers are never shared
    // concurrently with MediaPipe or another decoder thread.
    // Allocate native Mats lazily: if MediaPipe model initialization fails,
    // construction aborts before an instance exists to close these buffers.
    private val rgbaScratchDelegate = lazy(LazyThreadSafetyMode.NONE) { Mat() }
    private val scaledScratchDelegate = lazy(LazyThreadSafetyMode.NONE) { Mat() }
    private val rgbaScratch: Mat by rgbaScratchDelegate
    private val scaledScratch: Mat by scaledScratchDelegate
    private var reusableBitmap: Bitmap? = null

    init {
        require(maxFaces in 1..5)
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetBuffer(modelBuffer).build())
            .setRunningMode(RunningMode.VIDEO)
            .setNumFaces(maxFaces)
            .setMinFaceDetectionConfidence(0.35f)
            .setMinFacePresenceConfidence(0.35f)
            .setMinTrackingConfidence(0.35f)
            .build()
        landmarker = FaceLandmarker.createFromOptions(context, options)
    }

    @Synchronized
    fun analyze(frameBgr: Mat, timestampMs: Long): List<FaceGeometry> {
        check(!closed) { "Video Face Landmarker đã đóng." }
        require(!frameBgr.empty() && frameBgr.channels() == 3) {
            "Khung hình đầu vào phải là BGR có ba kênh."
        }
        // Decoder PTS can be duplicated. MediaPipe requires strictly increasing
        // timestamps, so sequence only its internal clock; keep source PTS intact
        // for tracking retention, rendering, and audio/video synchronization.
        val mediaPipeTimestampMs = timestampSequencer.next(timestampMs)

        Imgproc.cvtColor(frameBgr, rgbaScratch, Imgproc.COLOR_BGR2RGBA)
        val scale = min(1.0, MAX_ANALYSIS_EDGE.toDouble() / max(frameBgr.cols(), frameBgr.rows()))
        val analysisWidth = max(1, (frameBgr.cols() * scale).toInt())
        val analysisHeight = max(1, (frameBgr.rows() * scale).toInt())
        val analysisImage = if (analysisWidth == frameBgr.cols() && analysisHeight == frameBgr.rows()) {
            rgbaScratch
        } else {
            Imgproc.resize(
                rgbaScratch,
                scaledScratch,
                org.opencv.core.Size(analysisWidth.toDouble(), analysisHeight.toDouble()),
                0.0,
                0.0,
                Imgproc.INTER_AREA
            )
            scaledScratch
        }

        val frameBitmap = reusableBitmap?.takeIf {
            it.width == analysisWidth && it.height == analysisHeight && !it.isRecycled
        } ?: Bitmap.createBitmap(analysisWidth, analysisHeight, Bitmap.Config.ARGB_8888).also {
            reusableBitmap?.recycle()
            reusableBitmap = it
        }
        Utils.matToBitmap(analysisImage, frameBitmap)
        val mpImage = BitmapImageBuilder(frameBitmap).build()
        val result = try {
            landmarker.detectForVideo(mpImage, mediaPipeTimestampMs)
        } finally {
            mpImage.close()
        }
        return result.faceLandmarks().mapNotNull { face ->
            if (face.size < 468) return@mapNotNull null
            val points = face.map { point ->
                FaceLandmarkAnalyzer.Point(point.x(), point.y(), point.z())
            }
            if (points.any { !it.x.isFinite() || !it.y.isFinite() || !it.z.isFinite() }) {
                return@mapNotNull null
            }
            val minX = points.minOf { it.x }.coerceIn(0f, 1f)
            val minY = points.minOf { it.y }.coerceIn(0f, 1f)
            val maxX = points.maxOf { it.x }.coerceIn(0f, 1f)
            val maxY = points.maxOf { it.y }.coerceIn(0f, 1f)
            if (maxX <= minX || maxY <= minY) null
            else FaceGeometry(floatArrayOf(
                minX * frameBgr.cols(), minY * frameBgr.rows(),
                maxX * frameBgr.cols(), maxY * frameBgr.rows()
            ), points)
        }
    }

    companion object { private const val MAX_ANALYSIS_EDGE = 1024 }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true

        // Cleanup is best-effort for every native/MediaPipe resource. A failure
        // closing one component must not prevent the remaining buffers freeing.
        var cleanupFailure: Throwable? = null
        fun attemptCleanup(action: () -> Unit) {
            try {
                action()
            } catch (failure: Throwable) {
                val first = cleanupFailure
                if (first == null) cleanupFailure = failure
                else if (first !== failure) first.addSuppressed(failure)
            }
        }

        attemptCleanup { landmarker.close() }
        val bitmap = reusableBitmap
        reusableBitmap = null
        if (bitmap != null) attemptCleanup { bitmap.recycle() }
        if (scaledScratchDelegate.isInitialized()) {
            attemptCleanup { scaledScratch.release() }
        }
        if (rgbaScratchDelegate.isInitialized()) {
            attemptCleanup { rgbaScratch.release() }
        }

        cleanupFailure?.let { throw it }
    }
}
