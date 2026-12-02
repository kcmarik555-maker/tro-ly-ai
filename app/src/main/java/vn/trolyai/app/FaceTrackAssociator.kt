package vn.trolyai.app

import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Lightweight frame-to-frame face association for previewing a selected person
 * in a video. It uses box overlap and center displacement only; it is NOT a
 * biometric identity tracker and must not be treated as reliable through long
 * occlusion, scene cuts, or crossing people. Production export should combine
 * this with ArcFace embeddings and scene-cut handling.
 */
internal class FaceTrackAssociator(
    private val maxMissedFrames: Int = 8,
    private val maxCenterDistanceInFaceDiagonals: Float = 1.25f
) {
    data class Track(
        val id: Int,
        val box: FloatArray,
        val score: Float,
        val landmarks: List<ScrfdDecoder.Point>,
        val missedFrames: Int
    )

    data class Match(val trackId: Int, val detection: ScrfdDecoder.Detection)

    private data class MutableTrack(
        val id: Int,
        var box: FloatArray,
        var score: Float,
        var landmarks: List<ScrfdDecoder.Point>,
        var missedFrames: Int = 0
    )

    private data class CandidateMatch(
        val trackIndex: Int,
        val detectionIndex: Int,
        val cost: Float
    )

    private val tracks = mutableListOf<MutableTrack>()
    private var nextId = 1

    init {
        require(maxMissedFrames >= 0)
        require(maxCenterDistanceInFaceDiagonals > 0f)
    }

    @Synchronized
    fun update(detections: List<ScrfdDecoder.Detection>): List<Track> {
        val valid = detections.filter(::isValid)
        val candidates = ArrayList<CandidateMatch>()
        tracks.forEachIndexed { ti, track ->
            valid.forEachIndexed { di, detection ->
                val cost = associationCost(track.box, detection.box) ?: return@forEachIndexed
                candidates += CandidateMatch(ti, di, cost)
            }
        }
        val usedTracks = HashSet<Int>()
        val usedDetections = HashSet<Int>()
        candidates.sortedBy { it.cost }.forEach { candidate ->
            if (usedTracks.add(candidate.trackIndex) && usedDetections.add(candidate.detectionIndex)) {
                val track = tracks[candidate.trackIndex]
                val detection = valid[candidate.detectionIndex]
                track.box = detection.box.copyOf()
                track.score = detection.score
                track.landmarks = detection.landmarks.toList()
                track.missedFrames = 0
            } else {
                // Undo a one-sided reservation when the other side was already used.
                usedTracks.remove(candidate.trackIndex)
                usedDetections.remove(candidate.detectionIndex)
            }
        }

        val matchedTrackIndices = candidates.sortedBy { it.cost }
            .fold(mutableListOf<Int>() to mutableListOf<Int>()) { acc, candidate ->
                val (trackIds, detectionIds) = acc
                if (candidate.trackIndex !in trackIds && candidate.detectionIndex !in detectionIds) {
                    trackIds += candidate.trackIndex
                    detectionIds += candidate.detectionIndex
                }
                acc
            }.first.toSet()

        tracks.forEachIndexed { index, track ->
            if (index !in matchedTrackIndices) track.missedFrames++
        }
        tracks.removeAll { it.missedFrames > maxMissedFrames }

        // New detections create tracks unless already associated.
        val assignedDetectionIndices = HashSet<Int>()
        tracks.forEach { track ->
            valid.indices.firstOrNull { di ->
                di !in assignedDetectionIndices &&
                    associationCost(track.box, valid[di].box) == 0f
            }?.let { assignedDetectionIndices += it }
        }
        valid.forEachIndexed { index, detection ->
            if (index !in assignedDetectionIndices) {
                tracks += MutableTrack(
                    nextId++, detection.box.copyOf(), detection.score,
                    detection.landmarks.toList()
                )
            }
        }
        return tracks.map {
            Track(it.id, it.box.copyOf(), it.score, it.landmarks.toList(), it.missedFrames)
        }
    }

    @Synchronized
    fun reset() {
        tracks.clear()
        nextId = 1
    }

    private fun isValid(d: ScrfdDecoder.Detection): Boolean =
        d.box.size == 4 && d.box.all(Float::isFinite) &&
            d.box[2] > d.box[0] && d.box[3] > d.box[1] &&
            d.score.isFinite() && d.score in 0f..1f && d.landmarks.size == 5 &&
            d.landmarks.all { it.x.isFinite() && it.y.isFinite() }

    private fun associationCost(a: FloatArray, b: FloatArray): Float? {
        val aw = a[2] - a[0]
        val ah = a[3] - a[1]
        val bw = b[2] - b[0]
        val bh = b[3] - b[1]
        val acx = (a[0] + a[2]) * 0.5f
        val acy = (a[1] + a[3]) * 0.5f
        val bcx = (b[0] + b[2]) * 0.5f
        val bcy = (b[1] + b[3]) * 0.5f
        val diagonal = hypot(aw.toDouble(), ah.toDouble()).toFloat().coerceAtLeast(1f)
        val distance = hypot((acx - bcx).toDouble(), (acy - bcy).toDouble()).toFloat()
        val sizeRatio = max((aw * ah) / (bw * bh), (bw * bh) / (aw * ah))
        if (distance / diagonal > maxCenterDistanceInFaceDiagonals || sizeRatio > 3.5f) return null
        val left = max(a[0], b[0])
        val top = max(a[1], b[1])
        val right = min(a[2], b[2])
        val bottom = min(a[3], b[3])
        val intersection = max(0f, right - left) * max(0f, bottom - top)
        val union = aw * ah + bw * bh - intersection
        val iou = if (union > 0f) intersection / union else 0f
        if (iou < 0.01f && distance / diagonal > 0.65f) return null
        return (1f - iou) + distance / diagonal * 0.25f
    }
}
