package vn.trolyai.app

import android.graphics.Bitmap
import android.content.Context
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.imgproc.Imgproc
import java.io.File
import kotlin.math.hypot

/**
 * Stateful AlphaFace processor for decoded video frames.
 *
 * The caller selects target face indices on the first decoded frame. Those
 * faces are followed with ArcFace identity descriptors, motion-predicted
 * geometry, and global Hungarian assignment; detector ordering is never
 * treated as identity. Ambiguous identity candidates remain unmatched rather
 * than being guessed.
 *
 * This class operates on BGR Mats and owns reusable ONNX sessions. A video
 * decoder/renderer must convert each decoded frame to BGR, call this processor,
 * then render the modified frame. Face Mesh is mandatory by default: missing
 * landmarks abort the frame instead of silently producing an oval-mask result.
 * It is deliberately not a video exporter.
 */
internal class AlphaFaceVideoFrameProcessor(
    sourceBitmap: Bitmap,
    sourceFaceIndex: Int,
    scrfdModel: File,
    arcFaceModel: File,
    alphaFaceModel: File,
    intraOpThreads: Int = 2,
    private val maxTrackedFaces: Int = 5,
    landmarkContext: Context? = null,
    faceLandmarkerModel: File? = null,
    private val requireFaceMesh: Boolean = true,
    private val preferNnapi: Boolean = true
) : AutoCloseable {

    data class FrameResult(
        val detectedFaces: Int,
        val swappedTrackIds: List<Int>,
        val lostTrackIds: List<Int>
    )

    private data class Track(
        val id: Int,
        var box: FloatArray,
        var embedding: FloatArray,
        var landmarks: List<FaceAlignment.Point>,
        var meshLandmarks: List<FaceLandmarkAnalyzer.Point>? = null,
        val colorSmoother: FaceColorTemporalSmoother = FaceColorTemporalSmoother(),
        val maskSmoother: FaceMaskTemporalSmoother = FaceMaskTemporalSmoother(),
        var velocityX: Float = 0f,
        var velocityY: Float = 0f,
        var missedFrames: Int = 0,
        var lastSeenTimestampMs: Long = 0L
    )

    private data class TrackMatch(
        val assignments: Map<Int, Int>,
        val detectionEmbeddings: List<FloatArray>
    )

    private val detector: ScrfdFaceDetector
    private val recognizer: ArcFaceRecognizer
    private val swapper: AlphaFaceSwapper
    private val sourceEmbedding: FloatArray
    // Construct only after cheap argument/runtime validation, inside the
    // guarded initialization block so every later failure can close MediaPipe.
    private var faceMeshAnalyzer: FaceLandmarkVideoAnalyzer? = null
    private val tracks = linkedMapOf<Int, Track>()
    private val sceneCutDetector = SceneCutDetector()
    private var nextTrackId = 0
    private var initialized = false
    private var closed = false
    private var lastFrameTimestampMs: Long? = null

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
            if (landmarkContext != null && faceLandmarkerModel != null) {
                faceMeshAnalyzer = FaceLandmarkVideoAnalyzer(
                    landmarkContext, faceLandmarkerModel, maxTrackedFaces
                )
            }
            if (requireFaceMesh) check(faceMeshAnalyzer != null) {
                "Ảnh tĩnh yêu cầu Face Mesh nhưng bộ phân tích landmark chưa sẵn sàng."
            }
            Utils.bitmapToMat(sourceBitmap, sourceRgba)
            Imgproc.cvtColor(sourceRgba, sourceBgr, Imgproc.COLOR_RGBA2BGR)
            openedDetector = ScrfdFaceDetector(scrfdModel, intraOpThreads = intraOpThreads, preferNnapi = preferNnapi)
            openedRecognizer = ArcFaceRecognizer(arcFaceModel, intraOpThreads, preferNnapi)
            openedSwapper = AlphaFaceSwapper(alphaFaceModel, intraOpThreads, preferNnapi)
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
        } catch (failure: Throwable) {
            // Face Mesh owns native/task resources too. If model loading or
            // source-face validation fails, close it alongside the ONNX sessions.
            // Catch Throwable so initialization Errors do not strand native sessions.
            try { faceMeshAnalyzer?.close() } catch (cleanupFailure: Throwable) {
                if (cleanupFailure !== failure) failure.addSuppressed(cleanupFailure)
            }
            try { openedSwapper?.close() } catch (cleanupFailure: Throwable) {
                if (cleanupFailure !== failure) failure.addSuppressed(cleanupFailure)
            }
            try { openedRecognizer?.close() } catch (cleanupFailure: Throwable) {
                if (cleanupFailure !== failure) failure.addSuppressed(cleanupFailure)
            }
            try { openedDetector?.close() } catch (cleanupFailure: Throwable) {
                if (cleanupFailure !== failure) failure.addSuppressed(cleanupFailure)
            }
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
    fun processFirstFrame(frameBgr: Mat, selectedTargetIndices: Set<Int>, timestampMs: Long = 0L): FrameResult {
        check(!closed) { "Video frame processor đã đóng." }
        check(!initialized) { "Đã khởi tạo theo dõi khuôn mặt từ khung hình đầu tiên." }
        require(selectedTargetIndices.isNotEmpty() && selectedTargetIndices.size <= maxTrackedFaces) {
            "Chọn từ 1 đến $maxTrackedFaces khuôn mặt đích trên khung hình đầu tiên."
        }
        require(timestampMs >= 0L) { "Timestamp khung hình đầu tiên không hợp lệ." }
        validateFrame(frameBgr)
        sceneCutDetector.observe(sampleSceneLuma(frameBgr))
        val detections = detect(frameBgr)
        val invalid = selectedTargetIndices.filter { it !in detections.indices }
        require(invalid.isEmpty()) {
            "Chỉ số khuôn mặt đích không hợp lệ: ${invalid.joinToString()}."
        }
        // Reuse the first-frame descriptors for association instead of running
        // ArcFace a second time on the selected faces in swapTracked().
        val initialDetectionEmbeddings = linkedMapOf<Int, FloatArray>()
        try {
            selectedTargetIndices.sorted().forEach { index ->
                val detection = detections[index]
                val embedding = recognizer.embed(frameBgr, detection.landmarks.toAlignmentPoints())
                tracks[nextTrackId] = Track(
                    nextTrackId, detection.box.copyOf(), embedding,
                    detection.landmarks.toAlignmentPoints(),
                    lastSeenTimestampMs = timestampMs
                )
                initialDetectionEmbeddings[index] = embedding.copyOf()
                nextTrackId++
            }
            initialized = true
            lastFrameTimestampMs = timestampMs
            return swapTracked(frameBgr, detections, timestampMs, initialDetectionEmbeddings)
        } finally {
            // The track owns its own embedding; temporary association copies do not.
            initialDetectionEmbeddings.values.forEach { it.fill(0f) }
        }
    }

    /** Process the next decoded frame; unmatched tracks are temporarily skipped. */
    @Synchronized
    fun processFrame(frameBgr: Mat, timestampMs: Long): FrameResult {
        check(!closed) { "Video frame processor đã đóng." }
        check(initialized) { "Phải chọn khuôn mặt đích ở khung hình đầu tiên." }
        FaceTrackTimestampPolicy.requireNonDecreasing(lastFrameTimestampMs, timestampMs)
        validateFrame(frameBgr)
        if (sceneCutDetector.observe(sampleSceneLuma(frameBgr))) {
            throw IllegalStateException(
                "Phát hiện cảnh video đã thay đổi tại $timestampMs ms; đã dừng để tránh ghép nhầm danh tính. Hãy tách video tại điểm chuyển cảnh và chọn lại khuôn mặt."
            )
        }
        val detections = detect(frameBgr)
        val result = swapTracked(frameBgr, detections, timestampMs)
        lastFrameTimestampMs = timestampMs
        return result
    }

    private fun swapTracked(
        frameBgr: Mat,
        detections: List<ScrfdDecoder.Detection>,
        timestampMs: Long,
        precomputedDetectionEmbeddings: Map<Int, FloatArray> = emptyMap()
    ): FrameResult {
        // Expire stale identities BEFORE ArcFace/Hungarian association. If this
        // runs after matching, a face returning after the 1s retention window
        // could revive its old track merely because its embedding is similar.
        val expiredBeforeAssociation = tracks.values.filter { track ->
            TrackOcclusionPolicy.shouldExpire(
                missedFrames = track.missedFrames,
                lastSeenTimestampMs = track.lastSeenTimestampMs,
                currentTimestampMs = timestampMs,
                maxMissedFrames = MAX_MISSED_FRAMES,
                maxGapMs = MAX_MISSED_DURATION_MS
            )
        }.map { it.id }
        expiredBeforeAssociation.forEach { trackId ->
            tracks.remove(trackId)?.let { expiredTrack ->
                expiredTrack.embedding.fill(0f)
                expiredTrack.colorSmoother.reset()
                expiredTrack.maskSmoother.reset()
                expiredTrack.landmarks = emptyList()
                expiredTrack.meshLandmarks = null
            }
        }

        val meshFaces = try {
            faceMeshAnalyzer?.analyze(frameBgr, timestampMs).orEmpty()
        } catch (failure: Exception) {
            if (requireFaceMesh) throw IllegalStateException(
                "Không phân tích được Face Mesh; hủy ảnh để tránh kết quả mặt nạ kém chất lượng.", failure
            )
            // Video can continue with a conservative fallback while its export UX is improved.
            Log.w(TAG, "Face Mesh failed at " + timestampMs + "ms; using fallback mask", failure)
            emptyList()
        }
        val meshAssignments = FaceMeshAssignment.solve(
            detections.map { it.box },
            meshFaces.map { it.bounds },
            minimumIou = MIN_MESH_IOU,
            minimumMargin = MIN_MESH_MATCH_MARGIN
        )
        val match = matchTracks(frameBgr, detections, precomputedDetectionEmbeddings)
        val assignments = match.assignments
        val swapped = mutableListOf<Int>()
        val lost = mutableListOf<Int>()
        try {
            for ((trackId, track) in tracks) {
                val detectionIndex = assignments[trackId]
                if (detectionIndex == null) {
                    track.missedFrames++
                    // Do not carry stale geometry or color statistics across an
                    // occlusion/detector gap. Keep the identity descriptor only
                    // so ArcFace can safely reacquire the same person later.
                    track.landmarks = emptyList()
                    track.meshLandmarks = null
                    track.colorSmoother.reset()
                    track.maskSmoother.reset()
                    lost += trackId
                    continue
                }
                val detection = detections[detectionIndex]
                val wasMissing = track.missedFrames > 0
                val elapsedFrames = track.missedFrames + 1
                val velocity = FaceTrackMotion.updateVelocity(
                    track.box, detection.box, elapsedFrames,
                    track.velocityX, track.velocityY
                )
                track.velocityX = velocity.first
                track.velocityY = velocity.second
                track.box = detection.box.copyOf()
                val previousEmbedding = track.embedding
                track.embedding = blendEmbedding(previousEmbedding, match.detectionEmbeddings[detectionIndex])
                // The blended descriptor replaces the old track vector; clear the
                // superseded identity data instead of leaving it for GC to reclaim.
                previousEmbedding.fill(0f)
                track.missedFrames = 0
                track.lastSeenTimestampMs = timestampMs
                val rawLandmarks = detection.landmarks.toAlignmentPoints()
                val faceDiagonal = hypot(
                    (detection.box[2] - detection.box[0]).toDouble(),
                    (detection.box[3] - detection.box[1]).toDouble()
                ).toFloat().coerceAtLeast(1f)
                // A reacquired face may have moved or turned while invisible.
                // Start both landmark smoothers from fresh measurements instead
                // of blending against geometry from before the occlusion.
                val landmarks = if (wasMissing) rawLandmarks else FaceLandmarkSmoother.smooth(
                    track.landmarks, rawLandmarks,
                    currentWeight = LANDMARK_CURRENT_WEIGHT,
                    resetThresholdPx = faceDiagonal * LANDMARK_RESET_DIAGONAL_RATIO
                )
                track.landmarks = landmarks
                val crop = FaceCropWarper.warpAlphaFaceBgr(frameBgr, landmarks)
                try {
                    val inference = swapper.swapAlignedCrop(crop, sourceEmbedding)
                    val bytes = AlphaFacePostprocessor.outputRgbNchwToBgr8(inference.outputNchw)
                    val swappedCrop = Mat(256, 256, CvType.CV_8UC3)
                    try {
                        swappedCrop.put(0, 0, bytes)
                        val meshIndex = meshAssignments.getOrNull(detectionIndex) ?: -1
                        if (requireFaceMesh && meshIndex < 0) {
                            throw IllegalStateException(
                                "Không ghép được Face Mesh với khuôn mặt đích đã chọn; không xuất ảnh."
                            )
                        }
                        val adaptiveMask = if (meshIndex >= 0) {
                            try {
                                val rawMesh = meshFaces[meshIndex].landmarks
                                val stableMesh = FaceMeshTemporalSmoother.smooth(
                                    track.meshLandmarks,
                                    rawMesh,
                                    frameBgr.cols(),
                                    frameBgr.rows(),
                                    currentWeight = MESH_LANDMARK_CURRENT_WEIGHT,
                                    resetThresholdPx = faceDiagonal * MESH_LANDMARK_RESET_DIAGONAL_RATIO
                                )
                                track.meshLandmarks = stableMesh
                                val transform = FaceAlignment.estimateSimilarityRobust(
                                    landmarks, FaceAlignment.arcFace128Template(256, 256)
                                )
                                FaceMeshMaskAlpha.create(
                                    stableMesh,
                                    frameBgr.cols(), frameBgr.rows(), transform
                                )
                            } catch (failure: Exception) {
                                track.meshLandmarks = null
                                track.maskSmoother.reset()
                                if (requireFaceMesh) throw IllegalStateException(
                                    "Không tạo được mặt nạ Face Mesh hợp lệ; không xuất ảnh.", failure
                                )
                                Log.w(TAG, "Adaptive Face Mesh mask unavailable; using fallback", failure)
                                null
                            }
                        } else {
                            track.meshLandmarks = null
                            null
                        }
                        val stableMask = adaptiveMask?.let(track.maskSmoother::smooth)
                            ?: run { track.maskSmoother.reset(); null }
                        compositeCrop(frameBgr, swappedCrop, landmarks, detection.box, track.colorSmoother, stableMask)
                    } finally {
                        swappedCrop.release()
                    }
                } finally {
                    crop.release()
                }
                swapped += trackId
            }
        } finally {
            // Per-frame ArcFace descriptors are transient; only the smoothed
            // descriptor retained by each live track survives this frame.
            match.detectionEmbeddings.forEach { it.fill(0f) }
        }
        // A face that disappears for too long is dropped rather than reassigned
        // to a different person after an extended occlusion.
        val expired = tracks.values.filter { track ->
            TrackOcclusionPolicy.shouldExpire(
                missedFrames = track.missedFrames,
                lastSeenTimestampMs = track.lastSeenTimestampMs,
                currentTimestampMs = timestampMs,
                maxMissedFrames = MAX_MISSED_FRAMES,
                maxGapMs = MAX_MISSED_DURATION_MS
            )
        }.map { it.id }
        expired.forEach { trackId ->
            tracks.remove(trackId)?.let { expiredTrack ->
                expiredTrack.embedding.fill(0f)
                expiredTrack.colorSmoother.reset()
                expiredTrack.maskSmoother.reset()
            }
        }
        return FrameResult(detections.size, swapped, lost.filter { it !in expired })
    }

    private fun matchTracks(
        frameBgr: Mat,
        detections: List<ScrfdDecoder.Detection>,
        precomputedDetectionEmbeddings: Map<Int, FloatArray> = emptyMap()
    ): TrackMatch {
        // ArcFace identity features complement geometry. This prevents a track
        // from switching to a nearby face merely because detector ordering or
        // bounding-box overlap changed between adjacent frames.
        // Keep the list visible during construction so even a failure while
        // embedding a later detection can clear descriptors already produced.
        val embeddings = ArrayList<FloatArray>(detections.size)
        try {
            detections.forEachIndexed { index, detection ->
                val precomputed = precomputedDetectionEmbeddings[index]
                embeddings += precomputed?.copyOf()
                    ?: recognizer.embed(frameBgr, detection.landmarks.toAlignmentPoints())
            }
            val trackIds = tracks.keys.toList()
            // Detection geometry is immutable for this frame. Build it once,
            // not once per selected track, to reduce short-lived allocations
            // and GC pressure on long clips with multiple tracked faces.
            val detectionBoxes = detections.map { it.box }
            val scores = trackIds.map { trackId ->
                val track = tracks.getValue(trackId)
                val predictedBox = FaceTrackMotion.predictBox(
                    track.box, track.velocityX, track.velocityY, track.missedFrames + 1
                )
                val identitySimilarities = embeddings.map { candidateEmbedding ->
                    FaceIdentityMatcher.cosineSimilarity(track.embedding, candidateEmbedding)
                }
                // A visually similar but motion-impossible face must not
                // make two otherwise distinct candidates appear ambiguous.
                FaceTrackScoring.scoreCandidates(
                    predictedBox,
                    detectionBoxes,
                    identitySimilarities,
                    MIN_IDENTITY_SIMILARITY,
                    MIN_IDENTITY_MATCH_MARGIN
                )
            }

            // Solve the complete assignment globally; greedy matching can steal
            // the only plausible detection from another selected face on crossings.
            val assignedIndices = FaceTrackAssignment.solve(scores)
            val assignments = linkedMapOf<Int, Int>()
            trackIds.forEachIndexed { row, trackId ->
                val detectionIndex = assignedIndices[row]
                if (detectionIndex >= 0) assignments[trackId] = detectionIndex
            }
            return TrackMatch(assignments, embeddings)
        } catch (failure: Throwable) {
            embeddings.forEach { it.fill(0f) }
            throw failure
        }
    }

    private fun blendEmbedding(previous: FloatArray, current: FloatArray): FloatArray {
        require(previous.size == current.size && previous.isNotEmpty())
        val blended = FloatArray(previous.size) { index ->
            previous[index] * EMBEDDING_SMOOTHING + current[index] * (1f - EMBEDDING_SMOOTHING)
        }
        var normSquared = 0.0
        for (value in blended) normSquared += value.toDouble() * value.toDouble()
        if (normSquared <= 1e-20) {
            previous.fill(0f)
            return current.copyOf()
        }
        val norm = kotlin.math.sqrt(normSquared).toFloat()
        for (index in blended.indices) blended[index] /= norm
        previous.fill(0f)
        return blended
    }

    private fun detect(frameBgr: Mat): List<ScrfdDecoder.Detection> =
        detector.detect(frameBgr)

    private fun compositeCrop(
        targetBgr: Mat,
        swappedCrop: Mat,
        landmarks: List<FaceAlignment.Point>,
        box: FloatArray,
        colorSmoother: FaceColorTemporalSmoother,
        adaptiveMask: ByteArray?
    ) {
        AlphaFaceCompositor.paste(targetBgr, swappedCrop, landmarks, colorSmoother, adaptiveMask)
    }

    /**
     * Sample a small, evenly spaced grayscale signature using nine native row
     * reads per frame rather than allocating/downscaling a full image.
     */
    private fun sampleSceneLuma(frame: Mat): IntArray {
        val sampleColumns = 16
        val sampleRows = 9
        val rowBytes = ByteArray(frame.cols() * 3)
        val samples = IntArray(sampleColumns * sampleRows)
        var outputIndex = 0
        for (sampleY in 0 until sampleRows) {
            val y = sampleY * (frame.rows() - 1) / (sampleRows - 1)
            val elementsRead = frame.get(y, 0, rowBytes)
            check(elementsRead > 0) { "Không đọc được dữ liệu khung hình để kiểm tra chuyển cảnh." }
            for (sampleX in 0 until sampleColumns) {
                val x = sampleX * (frame.cols() - 1) / (sampleColumns - 1)
                val offset = x * 3
                val blue = rowBytes[offset].toInt() and 0xff
                val green = rowBytes[offset + 1].toInt() and 0xff
                val red = rowBytes[offset + 2].toInt() and 0xff
                samples[outputIndex++] = (29 * blue + 150 * green + 77 * red) shr 8
            }
        }
        return samples
    }

    private fun validateFrame(frame: Mat) {
        require(!frame.empty() && frame.channels() == 3 && frame.depth() == CvType.CV_8U) {
            "Khung hình phải là Mat BGR 8-bit có ba kênh."
        }
        require(frame.cols() in 32..3840 && frame.rows() in 32..3840 &&
            frame.cols().toLong() * frame.rows() <= MAX_FRAME_PIXELS) {
            "Khung hình vượt giới hạn xử lý hiện tại (tối đa 4K hoặc 8 MP)."
        }
    }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true

        // One native/session close failure must not prevent the remaining
        // ONNX and MediaPipe resources from being released.
        var cleanupFailure: Throwable? = null
        fun closeSafely(action: () -> Unit) {
            try {
                action()
            } catch (failure: Throwable) {
                val previous = cleanupFailure
                if (previous == null) cleanupFailure = failure
                else if (previous !== failure) previous.addSuppressed(failure)
            }
        }

        closeSafely { faceMeshAnalyzer?.close() }
        closeSafely { swapper.close() }
        closeSafely { recognizer.close() }
        closeSafely { detector.close() }

        sourceEmbedding.fill(0f)
        tracks.values.forEach { track ->
            track.embedding.fill(0f)
            closeSafely { track.colorSmoother.reset() }
            closeSafely { track.maskSmoother.reset() }
            track.meshLandmarks = null
            track.landmarks = emptyList()
        }
        tracks.clear()

        cleanupFailure?.let { throw it }
    }

    private fun List<ScrfdDecoder.Point>.toAlignmentPoints(): List<FaceAlignment.Point> {
        require(size == 5) { "SCRFD phải trả đúng 5 landmark." }
        return map { FaceAlignment.Point(it.x, it.y) }
    }

    companion object {
        private const val TAG = "AlphaFaceVideo"
        // Timestamp-based retention is FPS-independent; the frame cap is a hard safety bound.
        private const val MAX_MISSED_FRAMES = 120
        private const val MAX_MISSED_DURATION_MS = 1_000L
        // Conservative ambiguity margin; needs calibration on real device footage.
        private const val MIN_IDENTITY_MATCH_MARGIN = 0.05f
        private const val MIN_TRACK_IOU = 0.015f
        private const val MAX_CENTER_SHIFT = 0.65f
        private const val MIN_IDENTITY_SIMILARITY = 0.18f
        private const val IOU_WEIGHT = 0.40f
        private const val MOTION_WEIGHT = 0.15f
        private const val IDENTITY_WEIGHT = 0.45f
        private const val EMBEDDING_SMOOTHING = 0.80f
        private const val LANDMARK_CURRENT_WEIGHT = 0.65f
        private const val LANDMARK_RESET_DIAGONAL_RATIO = 0.45f
        private const val MESH_LANDMARK_CURRENT_WEIGHT = 0.75f
        private const val MESH_LANDMARK_RESET_DIAGONAL_RATIO = 0.30f
        private const val MAX_FRAME_PIXELS = 8_000_000L
        private const val MIN_MESH_IOU = 0.015f
        // Face Mesh has no identity embedding; reject near-tied contour matches.
        private const val MIN_MESH_MATCH_MARGIN = 0.03f
    }
}
