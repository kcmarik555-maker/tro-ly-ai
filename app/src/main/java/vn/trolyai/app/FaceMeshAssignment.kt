package vn.trolyai.app

import kotlin.math.max

/**
 * Associates SCRFD detections with Face Mesh outputs without forcing an
 * ambiguous geometry-only match. Face Mesh does not expose ArcFace identity,
 * so close competing overlaps must remain unmatched rather than borrow another
 * person's contour.
 */
internal object FaceMeshAssignment {
    fun solve(
        detectionBoxes: List<FloatArray>,
        meshBoxes: List<FloatArray>,
        minimumIou: Float = DEFAULT_MIN_IOU,
        minimumMargin: Float = DEFAULT_MIN_MARGIN
    ): IntArray {
        require(minimumIou.isFinite() && minimumIou in 0f..1f)
        require(minimumMargin.isFinite() && minimumMargin in 0f..1f)
        if (detectionBoxes.isEmpty()) return IntArray(0)
        if (meshBoxes.isEmpty()) return IntArray(detectionBoxes.size) { -1 }

        detectionBoxes.forEach { require(it.size == 4 && it.all(Float::isFinite)) }
        meshBoxes.forEach { require(it.size == 4 && it.all(Float::isFinite)) }

        val overlaps = detectionBoxes.map { detection ->
            meshBoxes.map { mesh -> iou(detection, mesh) }
        }
        val blocked = Array(detectionBoxes.size) { BooleanArray(meshBoxes.size) }

        // Row ambiguity: one detection overlaps multiple contours almost equally.
        for (detectionIndex in detectionBoxes.indices) {
            val viable = overlaps[detectionIndex].filter { it >= minimumIou }.sortedDescending()
            if (viable.size >= 2 && viable[0] - viable[1] < minimumMargin) {
                for (meshIndex in meshBoxes.indices) {
                    if (overlaps[detectionIndex][meshIndex] >= minimumIou) {
                        blocked[detectionIndex][meshIndex] = true
                    }
                }
            }
        }

        // Column ambiguity: one contour overlaps multiple detections almost equally.
        // Without identity evidence, assigning it to either detection is a guess.
        for (meshIndex in meshBoxes.indices) {
            val viable = detectionBoxes.indices
                .map { overlaps[it][meshIndex] }
                .filter { it >= minimumIou }
                .sortedDescending()
            if (viable.size >= 2 && viable[0] - viable[1] < minimumMargin) {
                for (detectionIndex in detectionBoxes.indices) {
                    if (overlaps[detectionIndex][meshIndex] >= minimumIou) {
                        blocked[detectionIndex][meshIndex] = true
                    }
                }
            }
        }

        val scores = overlaps.mapIndexed { detectionIndex, row ->
            row.mapIndexed { meshIndex, value ->
                value.takeIf { it >= minimumIou && !blocked[detectionIndex][meshIndex] }
            }
        }
        return FaceTrackAssignment.solve(scores)
    }

    private fun iou(a: FloatArray, b: FloatArray): Float {
        if (a[2] <= a[0] || a[3] <= a[1] || b[2] <= b[0] || b[3] <= b[1]) return 0f
        val left = max(a[0], b[0])
        val top = max(a[1], b[1])
        val right = minOf(a[2], b[2])
        val bottom = minOf(a[3], b[3])
        val intersection = (right - left).coerceAtLeast(0f) *
            (bottom - top).coerceAtLeast(0f)
        val areaA = (a[2] - a[0]) * (a[3] - a[1])
        val areaB = (b[2] - b[0]) * (b[3] - b[1])
        val union = areaA + areaB - intersection
        return if (union > 0f) intersection / union else 0f
    }

    private const val DEFAULT_MIN_IOU = 0.015f
    // Initial conservative geometry-only margin; must be calibrated on real clips.
    private const val DEFAULT_MIN_MARGIN = 0.03f
}
