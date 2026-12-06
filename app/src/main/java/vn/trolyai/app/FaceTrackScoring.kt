package vn.trolyai.app

import kotlin.math.hypot
import kotlin.math.max

/**
 * Conservative association score for an existing selected face track.
 * Identity is a hard gate: geometry alone must never override a low ArcFace
 * similarity, because that can silently swap a neighboring person's face.
 */
internal object FaceTrackScoring {
    /**
     * A track must not be forced onto one of two nearly identical identity
     * candidates. Returning true lets the caller leave that track unmatched
     * for this frame rather than risk swapping the wrong person.
     */
    fun hasAmbiguousIdentityCandidates(
        similarities: List<Float?>,
        minimumSimilarity: Float,
        minimumMargin: Float
    ): Boolean {
        require(minimumSimilarity.isFinite() && minimumSimilarity in -1f..1f)
        require(minimumMargin.isFinite() && minimumMargin in 0f..2f)
        val ranked = similarities.filterNotNull()
            .filter { it.isFinite() && it >= minimumSimilarity }
            .sortedDescending()
        // Float32 decimal values can land a few ULPs below an exact margin
        // (for example, 0.90f - 0.85f). Keep the boundary inclusive without
        // masking a genuinely smaller, meaningful identity margin.
        return ranked.size >= 2 && ranked[0] - ranked[1] < minimumMargin - IDENTITY_MARGIN_EPSILON
    }

    /**
     * Score candidate boxes and reject only when two motion-plausible detections
     * have nearly indistinguishable identity similarity for this track.
     */
    fun scoreCandidates(
        trackBox: FloatArray,
        candidateBoxes: List<FloatArray>,
        identitySimilarities: List<Float>,
        minimumSimilarity: Float,
        minimumMargin: Float
    ): List<Float?> {
        require(candidateBoxes.size == identitySimilarities.size) {
            "Candidate boxes and identity similarities must have equal sizes."
        }
        val scores = candidateBoxes.mapIndexed { index, box ->
            score(trackBox, box, identitySimilarities[index])
        }
        val plausibleSimilarities = identitySimilarities.mapIndexed { index, similarity ->
            if (scores[index] != null) similarity else null
        }
        return if (hasAmbiguousIdentityCandidates(
                plausibleSimilarities, minimumSimilarity, minimumMargin
            )
        ) {
            List(candidateBoxes.size) { null }
        } else {
            scores
        }
    }

    fun score(trackBox: FloatArray, candidateBox: FloatArray, identitySimilarity: Float): Float? {
        require(trackBox.size == 4 && candidateBox.size == 4)
        require(trackBox.all { it.isFinite() } && candidateBox.all { it.isFinite() })
        require(identitySimilarity.isFinite() && identitySimilarity in -1f..1f) {
            "ArcFace cosine similarity must be within [-1, 1]."
        }
        if (!validBox(trackBox) || !validBox(candidateBox)) return null

        val overlap = iou(trackBox, candidateBox)
        val oldCx = (trackBox[0] + trackBox[2]) * 0.5f
        val oldCy = (trackBox[1] + trackBox[3]) * 0.5f
        val newCx = (candidateBox[0] + candidateBox[2]) * 0.5f
        val newCy = (candidateBox[1] + candidateBox[3]) * 0.5f
        val oldDiagonal = hypot(
            (trackBox[2] - trackBox[0]).toDouble(),
            (trackBox[3] - trackBox[1]).toDouble()
        ).toFloat().coerceAtLeast(1f)
        val distance = hypot(
            (oldCx - newCx).toDouble(),
            (oldCy - newCy).toDouble()
        ).toFloat()

        // Fail closed: a large overlapping box is not proof of same identity.
        if (identitySimilarity < MIN_IDENTITY_SIMILARITY) return null
        if (overlap < MIN_TRACK_IOU &&
            distance > oldDiagonal * MAX_CENTER_SHIFT &&
            identitySimilarity < STRONG_IDENTITY_SIMILARITY
        ) return null

        val motionScore = (1f - distance / (oldDiagonal * 2f)).coerceIn(0f, 1f)
        val identityScore = ((identitySimilarity + 1f) * 0.5f).coerceIn(0f, 1f)
        return overlap * IOU_WEIGHT +
            motionScore * MOTION_WEIGHT +
            identityScore * IDENTITY_WEIGHT
    }

    private fun validBox(box: FloatArray): Boolean =
        box[2] > box[0] && box[3] > box[1]

    private fun iou(a: FloatArray, b: FloatArray): Float {
        val left = max(a[0], b[0])
        val top = max(a[1], b[1])
        val right = minOf(a[2], b[2])
        val bottom = minOf(a[3], b[3])
        val intersection = (right - left).coerceAtLeast(0f) * (bottom - top).coerceAtLeast(0f)
        val areaA = (a[2] - a[0]) * (a[3] - a[1])
        val areaB = (b[2] - b[0]) * (b[3] - b[1])
        val union = areaA + areaB - intersection
        return if (union > 0f) intersection / union else 0f
    }

    private const val IDENTITY_MARGIN_EPSILON = 0.000001f
    private const val MIN_TRACK_IOU = 0.015f
    private const val MAX_CENTER_SHIFT = 0.65f
    private const val MIN_IDENTITY_SIMILARITY = 0.18f
    private const val STRONG_IDENTITY_SIMILARITY = 0.48f
    private const val IOU_WEIGHT = 0.40f
    private const val MOTION_WEIGHT = 0.15f
    private const val IDENTITY_WEIGHT = 0.45f
}
