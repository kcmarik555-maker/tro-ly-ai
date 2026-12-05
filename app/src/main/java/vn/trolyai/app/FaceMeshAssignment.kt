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

        val scores = detectionBoxes.map { detection ->
            require(detection.size == 4 && detection.all(Float::isFinite))
            val overlaps = meshBoxes.map { mesh ->
                require(mesh.size == 4 && mesh.all(Float::isFinite))
                iou(detection, mesh)
            }
            val viable = overlaps.filter { it >= minimumIou }.sortedDescending()
            if (viable.size >= 2 && viable[0] - viable[1] < minimumMargin) {
                // No identity signal exists in Face Mesh to resolve this tie.
                List(meshBoxes.size) { null }
            } else {
                overlaps.map { it.takeIf { value -> value >= minimumIou } }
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
