package vn.trolyai.app

import kotlin.math.ceil
import kotlin.math.floor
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
        require(width.toLong() * height <= MAX_MASK_PIXELS) { "Mặt nạ vượt giới hạn kích thước." }
        require(landmarks.size >= 468) { "Face Mesh phải có ít nhất 468 điểm." }
        require(featherWidth.isFinite() && featherWidth > 0f)
        require(FACE_OVAL.all { it < landmarks.size })
        // Only the 36 contour points participate in this polygon. Rejecting a
        // frame because an unrelated iris/lip landmark is absent or non-finite
        // is unnecessarily brittle and does not improve mask safety.
        val polygon = FACE_OVAL.map { index ->
            val point = landmarks[index]
            require(point.x.isFinite() && point.y.isFinite()) {
                "Landmark thuộc đường viền khuôn mặt không hữu hạn."
            }
            frameToCrop.map(FaceAlignment.Point(point.x * imageWidth, point.y * imageHeight))
        }
        require(polygon.all { it.x.isFinite() && it.y.isFinite() }) {
            "Không thể chiếu Face Mesh vào vùng căn chỉnh."
        }
        require(isValidContour(polygon)) {
            "Đường viền Face Mesh bị suy biến hoặc tự giao nhau; từ chối tạo mặt nạ."
        }

        val output = ByteArray(width * height)
        val halfFeather = featherWidth / 2f
        val polygonMinY = polygon.minOf { it.y }
        val polygonMaxY = polygon.maxOf { it.y }
        val firstRow = floor(polygonMinY).toInt().coerceIn(0, height - 1)
        val lastRow = ceil(polygonMaxY).toInt().coerceIn(0, height - 1)

        // Fast scanline fill: interior pixels are immediately opaque. This avoids
        // testing every pixel against all 36 contour edges.
        val intersections = ArrayList<Float>(FACE_OVAL.size)
        if (polygonMaxY >= 0f && polygonMinY < height.toFloat()) {
            for (y in firstRow..lastRow) {
                val scanY = y + 0.5f
                intersections.clear()
                for (i in polygon.indices) {
                    val a = polygon[i]
                    val b = polygon[(i + 1) % polygon.size]
                    if ((a.y > scanY) != (b.y > scanY)) {
                        intersections += a.x + (scanY - a.y) * (b.x - a.x) / (b.y - a.y)
                    }
                }
                intersections.sort()
                var pair = 0
                while (pair + 1 < intersections.size) {
                    val left = intersections[pair]
                    val right = intersections[pair + 1]
                    val fromX = ceil(left - 0.5f).toInt().coerceAtLeast(0)
                    val toX = (ceil(right - 0.5f).toInt() - 1).coerceAtMost(width - 1)
                    if (fromX <= toX) {
                        java.util.Arrays.fill(output, y * width + fromX, y * width + toX + 1, 0xff.toByte())
                    }
                    pair += 2
                }
            }
        }

        // Calculate exact distance only in narrow strips around contour segments.
        // The work is proportional to perimeter * feather width, not face area.
        val distanceToEdge = FloatArray(width * height) { Float.POSITIVE_INFINITY }
        for (i in polygon.indices) {
            val a = polygon[i]
            val b = polygon[(i + 1) % polygon.size]
            val left = floor(min(a.x, b.x) - halfFeather).toInt().coerceAtLeast(0)
            val right = ceil(max(a.x, b.x) + halfFeather).toInt().coerceAtMost(width - 1)
            val top = floor(min(a.y, b.y) - halfFeather).toInt().coerceAtLeast(0)
            val bottom = ceil(max(a.y, b.y) + halfFeather).toInt().coerceAtMost(height - 1)
            if (left > right || top > bottom) continue
            for (y in top..bottom) {
                val py = y + 0.5f
                for (x in left..right) {
                    val px = x + 0.5f
                    val distance = segmentDistance(px, py, a.x, a.y, b.x, b.y)
                    if (distance < halfFeather) {
                        val index = y * width + x
                        if (distance < distanceToEdge[index]) distanceToEdge[index] = distance
                    }
                }
            }
        }

        for (index in distanceToEdge.indices) {
            val distance = distanceToEdge[index]
            if (!distance.isFinite()) continue
            val x = index % width
            val y = index / width
            val inside = contains(polygon, x + 0.5f, y + 0.5f)
            val signedDistance = if (inside) distance else -distance
            val alpha = ((signedDistance + halfFeather) / featherWidth).coerceIn(0f, 1f)
            output[index] = (alpha * 255f + 0.5f).toInt().toByte()
        }
        return output
    }

    /** Reject collapsed or self-crossing contours before rasterization. */
    private fun isValidContour(points: List<FaceAlignment.Point>): Boolean {
        if (points.size < 3) return false
        var twiceArea = 0.0
        for (index in points.indices) {
            val a = points[index]
            val b = points[(index + 1) % points.size]
            twiceArea += a.x.toDouble() * b.y - b.x.toDouble() * a.y
        }
        if (!twiceArea.isFinite() || kotlin.math.abs(twiceArea) < MIN_CONTOUR_TWICE_AREA) {
            return false
        }

        for (first in points.indices) {
            val firstNext = (first + 1) % points.size
            for (second in first + 1 until points.size) {
                val secondNext = (second + 1) % points.size
                // Adjacent edges share a legitimate endpoint.
                if (first == second || firstNext == second || secondNext == first) continue
                if (segmentsIntersect(
                        points[first], points[firstNext], points[second], points[secondNext]
                    )
                ) return false
            }
        }
        return true
    }

    internal fun segmentsIntersect(
        a: FaceAlignment.Point, b: FaceAlignment.Point,
        c: FaceAlignment.Point, d: FaceAlignment.Point
    ): Boolean {
        fun orientation(p: FaceAlignment.Point, q: FaceAlignment.Point, r: FaceAlignment.Point): Double =
            (q.x - p.x).toDouble() * (r.y - p.y).toDouble() -
                (q.y - p.y).toDouble() * (r.x - p.x).toDouble()

        fun onSegment(p: FaceAlignment.Point, q: FaceAlignment.Point, r: FaceAlignment.Point): Boolean =
            q.x.toDouble() >= min(p.x, r.x) - GEOMETRY_EPSILON &&
                q.x.toDouble() <= max(p.x, r.x) + GEOMETRY_EPSILON &&
                q.y.toDouble() >= min(p.y, r.y) - GEOMETRY_EPSILON &&
                q.y.toDouble() <= max(p.y, r.y) + GEOMETRY_EPSILON

        fun sign(value: Double): Int = when {
            value > GEOMETRY_EPSILON -> 1
            value < -GEOMETRY_EPSILON -> -1
            else -> 0
        }

        val abC = orientation(a, b, c)
        val abD = orientation(a, b, d)
        val cdA = orientation(c, d, a)
        val cdB = orientation(c, d, b)
        if (sign(abC) * sign(abD) < 0 && sign(cdA) * sign(cdB) < 0) return true

        // Non-adjacent edges touching at a point or overlapping collinearly
        // are also invalid: either case can produce a folded/ambiguous mask.
        return (sign(abC) == 0 && onSegment(a, c, b)) ||
            (sign(abD) == 0 && onSegment(a, d, b)) ||
            (sign(cdA) == 0 && onSegment(c, a, d)) ||
            (sign(cdB) == 0 && onSegment(c, b, d))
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

    private const val MAX_MASK_PIXELS = 4_194_304L
    private const val MIN_CONTOUR_TWICE_AREA = 128.0
    private const val GEOMETRY_EPSILON = 1e-6
}
