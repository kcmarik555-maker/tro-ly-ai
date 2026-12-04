package vn.trolyai.app

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import java.io.File
import kotlin.math.hypot
import kotlin.math.max

/**
 * Stateful AlphaFace processor for decoded video frames.
 *
 * The caller selects target face indices on the first decoded frame. Those
 * faces are then followed between frames using bounding-box overlap and
 * center-distance gating; detector ordering is not treated as identity.
 *
 * This class operates on BGR Mats and owns reusable ONNX sessions. A video
 * decoder/renderer must convert each decoded frame to BGR, call this processor,
 * then render the modified frame. It is deliberately not a video exporter.
 */
internal class AlphaFaceVideoFrameProcessor(
    sourceBitmap: Bitmap,
    sourceFaceIndex: Int,
    scrfdModel: File,
    arcFaceModel: File,
    alphaFaceModel: File,
    intraOpThreads: Int = 2,
    private val maxTrackedFaces: Int = 5
) : AutoCloseable {

    data class FrameResult(
        val detectedFaces: Int,
        val swappedTrackIds: List<Int>,
        val lostTrackIds: List<Int>
    )

    private data class Track(
        val id: Int,
        var box: FloatArray,
        var missedFrames: Int = 0
    )

    private val detector: ScrfdFaceDetector
    private val recognizer: ArcFaceRecognizer
    private val swapper: AlphaFaceSwapper
    private val sourceEmbedding: FloatArray
    private val tracks = linkedMapOf<Int, Track>()
    private var nextTrackId = 0
    private var initialized = false
    private var closed = false

    init {
        require(!sourceBitmap.isRecycled && sourceBitmap.width > 0 && sourceBitmap.height > 0) {
            "Ảnh khuôn mặt nguồn không hợp lệ."
        }
        require(maxTrackedFaces in 1..5)
        require(org.opencv.android.OpenCVLoader.initLocal()) {
            "Không khởi tạo được OpenCV native runtime."
        }

        val sourceRgba = Mat()
        val sourceBgr = Mat()
        var openedDetector: ScrfdFaceDetector? = null
        var openedRecognizer: ArcFaceRecognizer? = null
        var openedSwapper: AlphaFaceSwapper? = null
        try {
            Utils.bitmapToMat(sourceBitmap, sourceRgba)
            Imgproc.cvtColor(sourceRgba, sourceBgr, Imgproc.COLOR_RGBA2BGR)
            openedDetector = ScrfdFaceDetector(scrfdModel, intraOpThreads = intraOpThreads)
            openedRecognizer = ArcFaceRecognizer(arcFaceModel, intraOpThreads)
            openedSwapper = AlphaFaceSwapper(alphaFaceModel, intraOpThreads)
            val sourceFaces = openedDetector.detect(sourceBitmap)
            require(sourceFaceIndex in sourceFaces.indices) {
                "Không tìm thấy khuôn mặt nguồn ở lựa chọn số ${sourceFaceIndex + 1}."
            }
            sourceEmbedding = openedRecognizer.embedRaw(
                sourceBgr, sourceFaces[sourceFaceIndex].landmarks.toAlignmentPoints()
            )
            detector = openedDetector ?: error("SCRFD chưa khởi tạo.")
            recognizer = openedRecognizer ?: error("ArcFace chưa khởi tạo.")
            swapper = openedSwapper ?: error("AlphaFace chưa khởi tạo.")
        } catch (failure: Exception) {
            openedSwapper?.close()
            openedRecognizer?.close()
            openedDetector?.close()
            throw failure
        } finally {
            sourceRgba.release()
            sourceBgr.release()
        }
    }

    /**
     * Select faces by detector index on the first video frame and process it.
     * Selection IDs remain stable even when SCRFD changes result ordering.
     */
    @Synchronized
    fun processFirstFrame(frameBgr: Mat, selectedTargetIndices: Set<Int>): FrameResult {
        check(!closed) { "Video frame processor đã đóng." }
        check(!initialized) { "Đã khởi tạo theo dõi khuôn mặt từ khung hình đầu tiên." }
        require(selectedTargetIndices.isNotEmpty() && selectedTargetIndices.size <= maxTrackedFaces) {
            "Chọn từ 1 đến $maxTrackedFaces khuôn mặt đích trên khung hình đầu tiên."
        }
        validateFrame(frameBgr)
        val detections = detect(frameBgr)
        val invalid = selectedTargetIndices.filter { it !in detections.indices }
        require(invalid.isEmpty()) {
            "Chỉ số khuôn mặt đích không hợp lệ: ${invalid.joinToString()}."
        }
        selectedTargetIndices.sorted().forEach { index ->
            tracks[nextTrackId] = Track(nextTrackId, detections[index].box.copyOf())
            nextTrackId++
        }
        initialized = true
        return swapTracked(frameBgr, detections)
    }

    /** Process the next decoded frame; unmatched tracks are temporarily skipped. */
    @Synchronized
    fun processFrame(frameBgr: Mat): FrameResult {
        check(!closed) { "Video frame processor đã đóng." }
        check(initialized) { "Phải chọn khuôn mặt đích ở khung hình đầu tiên." }
        validateFrame(frameBgr)
        val detections = detect(frameBgr)
        return swapTracked(frameBgr, detections)
    }

    private fun swapTracked(
        frameBgr: Mat,
        detections: List<ScrfdDecoder.Detection>
    ): FrameResult {
        val assignments = matchTracks(detections)
        val swapped = mutableListOf<Int>()
        val lost = mutableListOf<Int>()
        for ((trackId, track) in tracks) {
            val detectionIndex = assignments[trackId]
            if (detectionIndex == null) {
                track.missedFrames++
                lost += trackId
                continue
            }
            val detection = detections[detectionIndex]
            track.box = detection.box.copyOf()
            track.missedFrames = 0
            val landmarks = detection.landmarks.toAlignmentPoints()
            val crop = FaceCropWarper.warpAlphaFaceBgr(frameBgr, landmarks)
            try {
                val inference = swapper.swapAlignedCrop(crop, sourceEmbedding)
                val bytes = AlphaFacePostprocessor.outputRgbNchwToBgr8(inference.outputNchw)
                val swappedCrop = Mat(256, 256, CvType.CV_8UC3)
                try {
                    swappedCrop.put(0, 0, bytes)
                    compositeCrop(frameBgr, swappedCrop, landmarks, detection.box)
                } finally {
                    swappedCrop.release()
                }
            } finally {
                crop.release()
            }
            swapped += trackId
        }
        // A face that disappears for too long is dropped rather than reassigned
        // to a different person after an extended occlusion.
        val expired = tracks.values.filter { it.missedFrames > MAX_MISSED_FRAMES }.map { it.id }
        expired.forEach { tracks.remove(it) }
        return FrameResult(detections.size, swapped, lost.filter { it !in expired })
    }

    private fun matchTracks(
        detections: List<ScrfdDecoder.Detection>
    ): Map<Int, Int> {
        val available = detections.indices.toMutableSet()
        val result = linkedMapOf<Int, Int>()
        // Greedy best match per track; track order is stable from initial selection.
        for ((trackId, track) in tracks) {
            var bestIndex = -1
            var bestScore = Float.NEGATIVE_INFINITY
            for (index in available) {
                val candidate = detections[index].box
                val overlap = iou(track.box, candidate)
                val oldCx = (track.box[0] + track.box[2]) * 0.5f
                val oldCy = (track.box[1] + track.box[3]) * 0.5f
                val newCx = (candidate[0] + candidate[2]) * 0.5f
                val newCy = (candidate[1] + candidate[3]) * 0.5f
                val oldDiag = hypot(
                    (track.box[2] - track.box[0]).toDouble(),
                    (track.box[3] - track.box[1]).toDouble()
                ).toFloat().coerceAtLeast(1f)
                val distance = hypot((oldCx - newCx).toDouble(), (oldCy - newCy).toDouble()).toFloat()
                if (overlap < MIN_TRACK_IOU && distance > oldDiag * MAX_CENTER_SHIFT) continue
                val score = overlap - 0.15f * (distance / oldDiag)
                if (score > bestScore) {
                    bestScore = score
                    bestIndex = index
                }
            }
            if (bestIndex >= 0) {
                result[trackId] = bestIndex
                available.remove(bestIndex)
            }
        }
        return result
    }

    private fun detect(frameBgr: Mat): List<ScrfdDecoder.Detection> {
        val rgba = Mat()
        val bitmap = Bitmap.createBitmap(frameBgr.cols(), frameBgr.rows(), Bitmap.Config.ARGB_8888)
        try {
            Imgproc.cvtColor(frameBgr, rgba, Imgproc.COLOR_BGR2RGBA)
            Utils.matToBitmap(rgba, bitmap)
            return detector.detect(bitmap)
        } finally {
            bitmap.recycle()
            rgba.release()
        }
    }

    private fun compositeCrop(
        targetBgr: Mat,
        swappedCrop: Mat,
        landmarks: List<FaceAlignment.Point>,
        box: FloatArray
    ) {
        val transform = FaceAlignment.estimateSimilarity(
            landmarks, FaceAlignment.arcFace128Template(256, 256)
        )
        val forward = Mat(2, 3, CvType.CV_64F)
        val inverse = Mat()
        val warpedFace = Mat.zeros(targetBgr.rows(), targetBgr.cols(), CvType.CV_8UC3)
        val cropMask = Mat.zeros(256, 256, CvType.CV_8UC1)
        val fullMask = Mat.zeros(targetBgr.rows(), targetBgr.cols(), CvType.CV_8UC1)
        val blended = Mat()
        try {
            forward.put(0, 0, *doubleArrayOf(
                transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
            ))
            Imgproc.invertAffineTransform(forward, inverse)
            Imgproc.warpAffine(
                swappedCrop, warpedFace, inverse,
                Size(targetBgr.cols().toDouble(), targetBgr.rows().toDouble()),
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0)
            )
            Imgproc.ellipse(
                cropMask, Point(128.0, 135.0), Size(91.0, 113.0),
                0.0, 0.0, 360.0, Scalar(255.0), -1
            )
            Imgproc.warpAffine(
                cropMask, fullMask, inverse,
                Size(targetBgr.cols().toDouble(), targetBgr.rows().toDouble()),
                Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0)
            )
            val center = Point(
                ((box[0] + box[2]) / 2f).toDouble().coerceIn(1.0, targetBgr.cols() - 2.0),
                ((box[1] + box[3]) / 2f).toDouble().coerceIn(1.0, targetBgr.rows() - 2.0)
            )
            try {
                Photo.seamlessClone(warpedFace, targetBgr, fullMask, center, blended, Photo.NORMAL_CLONE)
                blended.copyTo(targetBgr)
            } catch (_: org.opencv.core.CvException) {
                // seamlessClone can reject masks near frame boundaries or with
                // degenerate geometry. Keep the processed face rather than
                // aborting the entire video; masked copy avoids black warp borders.
                warpedFace.copyTo(targetBgr, fullMask)
            }
        } finally {
            forward.release()
            inverse.release()
            warpedFace.release()
            cropMask.release()
            fullMask.release()
            blended.release()
        }
    }

    private fun validateFrame(frame: Mat) {
        require(!frame.empty() && frame.channels() == 3 && frame.depth() == CvType.CV_8U) {
            "Khung hình phải là Mat BGR 8-bit có ba kênh."
        }
        require(frame.cols() in 32..3840 && frame.rows() in 32..2160 &&
            frame.cols().toLong() * frame.rows() <= MAX_FRAME_PIXELS) {
            "Khung hình vượt giới hạn xử lý hiện tại (tối đa 4K hoặc 8 MP)."
        }
    }

    private fun iou(a: FloatArray, b: FloatArray): Float {
        val left = max(a[0], b[0])
        val top = max(a[1], b[1])
        val right = kotlin.math.min(a[2], b[2])
        val bottom = kotlin.math.min(a[3], b[3])
        val intersection = (right - left).coerceAtLeast(0f) * (bottom - top).coerceAtLeast(0f)
        val areaA = (a[2] - a[0]).coerceAtLeast(0f) * (a[3] - a[1]).coerceAtLeast(0f)
        val areaB = (b[2] - b[0]).coerceAtLeast(0f) * (b[3] - b[1]).coerceAtLeast(0f)
        val union = areaA + areaB - intersection
        return if (union > 0f) intersection / union else 0f
    }

    override fun close() {
        if (closed) return
        closed = true
        swapper.close()
        recognizer.close()
        detector.close()
        sourceEmbedding.fill(0f)
        tracks.clear()
    }

    private fun List<ScrfdDecoder.Point>.toAlignmentPoints(): List<FaceAlignment.Point> {
        require(size == 5) { "SCRFD phải trả đúng 5 landmark." }
        return map { FaceAlignment.Point(it.x, it.y) }
    }

    companion object {
        private const val MAX_MISSED_FRAMES = 8
        private const val MIN_TRACK_IOU = 0.015f
        private const val MAX_CENTER_SHIFT = 0.65f
        private const val MAX_FRAME_PIXELS = 8_000_000L
    }
}
