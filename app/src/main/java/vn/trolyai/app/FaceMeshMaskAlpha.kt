package vn.trolyai.app

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Rasterizes the MediaPipe Face Mesh face-oval contour in AlphaFace crop space.
 * Input points are normalized full-frame coordinates; the supplied affine transform
 * must be the same source-frame -> 256x256 transform used by FaceCropWarper.
 *
 * This is geometry-only. It does not identify hair, hands, glasses, or other occluders.
 */
internal object FaceMeshMaskAlpha {
    // Canonical MediaPipe Face Mesh outer face-oval connection, ordered around the face.
    private val FACE_OVAL = intArrayOf(
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    )

    fun create(
        landmarks: List<FaceLandmarkAnalyzer.Point>,
        imageWidth: Int,
        imageHeight: Int,
        frameToCrop: FaceAlignment.Matrix2x3,
        width: Int = 256,
        height: Int = 256,
        featherWidth: Float = 18f
    ): ByteArray {
        require(imageWidth > 0 && imageHeight > 0 && width > 0 && height > 0)
        require(landmarks.size >= 468) { "Face Mesh phải có ít nhất 468 điểm." }
        require(featherWidth.isFinite() && featherWidth > 0f)
        require(FACE_OVAL.all { it < landmarks.size })
        require(landmarks.all { it.x.isFinite() && it.y.isFinite() })
        val polygon = FACE_OVAL.map { index ->
            val point = landmarks[index]
            frameToCrop.map(FaceAlignment.Point(point.x * imageWidth, point.y * imageHeight))
        }
        require(polygon.all { it.x.isFinite() && it.y.isFinite() }) {
            "Không thể chiếu Face Mesh vào vùng căn chỉnh."
        }
        val minX = polygon.minOf { it.x }.coerceIn(0f, (width - 1).toFloat())
        val maxX = polygon.maxOf { it.x }.coerceIn(0f, (width - 1).toFloat())
        val minY = polygon.minOf { it.y }.coerceIn(0f, (height - 1).toFloat())
        val maxY = polygon.maxOf { it.y }.coerceIn(0f, (height - 1).toFloat())
        val output = ByteArray(width * height)
        val halfFeather = featherWidth / 2f
        val startX = max(0, kotlin.math.floor(minX - halfFeather).toInt())
        val endX = min(width - 1, kotlin.math.ceil(maxX + halfFeather).toInt())
        val startY = max(0, kotlin.math.floor(minY - halfFeather).toInt())
        val endY = min(height - 1, kotlin.math.ceil(maxY + halfFeather).toInt())

        for (y in startY..endY) {
            for (x in startX..endX) {
                val inside = contains(polygon, x + 0.5f, y + 0.5f)
                var distance = Float.POSITIVE_INFINITY
                for (i in polygon.indices) {
                    val a = polygon[i]
                    val b = polygon[(i + 1) % polygon.size]
                    distance = min(distance, segmentDistance(x + 0.5f, y + 0.5f, a.x, a.y, b.x, b.y))
                }
                val signedDistance = if (inside) distance else -distance
                val alpha = ((signedDistance + halfFeather) / featherWidth).coerceIn(0f, 1f)
                output[y * width + x] = (alpha * 255f + 0.5f).toInt().toByte()
            }
        }
        return output
    }

    private fun contains(points: List<FaceAlignment.Point>, x: Float, y: Float): Boolean {
        var inside = false
        var j = points.lastIndex
        for (i in points.indices) {
            val a = points[i]
            val b = points[j]
            if ((a.y > y) != (b.y > y)) {
                val crossingX = (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x
                if (x < crossingX) inside = !inside
            }
            j = i
        }
        return inside
    }

    private fun segmentDistance(
        px: Float, py: Float, ax: Float, ay: Float, bx: Float, by: Float
    ): Float {
        val dx = bx - ax
        val dy = by - ay
        val lengthSquared = dx * dx + dy * dy
        if (lengthSquared <= 1e-12f) return hypot(px - ax, py - ay)
        val t = (((px - ax) * dx + (py - ay) * dy) / lengthSquared).coerceIn(0f, 1f)
        return hypot(px - (ax + t * dx), py - (ay + t * dy))
    }
}
