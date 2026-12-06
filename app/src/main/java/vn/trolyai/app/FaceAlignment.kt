package vn.trolyai.app

import kotlin.math.abs

/**
 * Five-point similarity alignment used before ArcFace/AlphaFace inference.
 *
 * Fits a 4-DOF partial affine transform and offers a deterministic five-point
 * RANSAC pass to reject a bad landmark before alignment. The SCRFD landmarks are expected to be
 * ordered: left eye, right eye, nose, left mouth, right mouth.
 *
 * This computes geometry only; image resampling and model tensor normalization
 * are deliberately separate so their color/interpolation contracts can be tested.
 */
internal object FaceAlignment {
    data class Point(val x: Float, val y: Float)
    data class Matrix2x3(
        val m00: Float, val m01: Float, val m02: Float,
        val m10: Float, val m11: Float, val m12: Float
    ) {
        fun map(point: Point): Point = Point(
            m00 * point.x + m01 * point.y + m02,
            m10 * point.x + m11 * point.y + m12
        )
    }

    // FaceFusion WARP_TEMPLATE_SET['arcface_128'] scaled to requested crop size.
    fun arcFace128Template(width: Int = 256, height: Int = 256): List<Point> {
        require(width > 0 && height > 0)
        val normalized = arrayOf(
            0.36167656f to 0.40387734f,
            0.63696719f to 0.40235469f,
            0.50019687f to 0.56044219f,
            0.38710391f to 0.72160547f,
            0.61507734f to 0.72034453f
        )
        return normalized.map { Point(it.first * width, it.second * height) }
    }

    // InsightFace/ArcFace 112x112 recognition alignment reference.
    fun arcFace112Template(): List<Point> = listOf(
        Point(38.2946f, 51.6963f),
        Point(73.5318f, 51.5014f),
        Point(56.0252f, 71.7366f),
        Point(41.5493f, 92.3655f),
        Point(70.7299f, 92.2041f)
    )

    /**
     * Deterministic RANSAC over all ten two-landmark samples. Each candidate
     * is scored in 256px crop coordinates; the best set (at least three points)
     * is refit by least squares. A 32px residual rejects gross landmark
     * displacement without treating ordinary detector jitter as an outlier.
     */
    fun estimateSimilarityRobust(
        source: List<Point>,
        target: List<Point>,
        inlierThresholdPx: Double = 32.0
    ): Matrix2x3 {
        require(source.size == 5 && target.size == 5) {
            "RANSAC căn chỉnh cần đúng 5 cặp landmark."
        }
        require(inlierThresholdPx.isFinite() && inlierThresholdPx > 0.0)
        require((source + target).all { it.x.isFinite() && it.y.isFinite() }) {
            "Landmark chứa giá trị không hữu hạn."
        }

        var bestInliers = emptyList<Int>()
        var bestError = Double.POSITIVE_INFINITY
        val thresholdSquared = inlierThresholdPx * inlierThresholdPx
        for (i in 0 until 4) {
            for (j in i + 1 until 5) {
                val candidate = try {
                    estimateSimilarity(
                        listOf(source[i], source[j]),
                        listOf(target[i], target[j])
                    )
                } catch (_: IllegalArgumentException) {
                    continue
                }
                val inliers = ArrayList<Int>(5)
                var squaredError = 0.0
                for (k in 0 until 5) {
                    val mapped = candidate.map(source[k])
                    val dx = mapped.x - target[k].x
                    val dy = mapped.y - target[k].y
                    val error = dx.toDouble() * dx + dy.toDouble() * dy
                    if (error <= thresholdSquared) {
                        inliers.add(k)
                        squaredError += error
                    }
                }
                if (inliers.size > bestInliers.size ||
                    (inliers.size == bestInliers.size && squaredError < bestError)
                ) {
                    bestInliers = inliers
                    bestError = squaredError
                }
            }
        }
        require(bestInliers.size >= 3) {
            "Landmark không nhất quán: RANSAC tìm được dưới 3 điểm tin cậy."
        }
        return estimateSimilarity(
            bestInliers.map { source[it] },
            bestInliers.map { target[it] }
        )
    }

    /**
     * Least-squares similarity transform mapping source landmarks into target
     * crop coordinates: [a -b tx; b a ty]. Rejects degenerate/non-finite inputs.
     */
    fun estimateSimilarity(source: List<Point>, target: List<Point>): Matrix2x3 {
        require(source.size == target.size && source.size >= 2) { "Cần ít nhất 2 cặp landmark tương ứng." }
        require((source + target).all { it.x.isFinite() && it.y.isFinite() }) {
            "Landmark chứa giá trị không hữu hạn."
        }
        val sx = source.map { it.x.toDouble() }.average()
        val sy = source.map { it.y.toDouble() }.average()
        val tx = target.map { it.x.toDouble() }.average()
        val ty = target.map { it.y.toDouble() }.average()
        var denominator = 0.0
        var numeratorA = 0.0
        var numeratorB = 0.0
        for (i in source.indices) {
            val x = source[i].x - sx
            val y = source[i].y - sy
            val u = target[i].x - tx
            val v = target[i].y - ty
            denominator += x * x + y * y
            numeratorA += x * u + y * v
            numeratorB += x * v - y * u
        }
        require(denominator > 1e-8 && denominator.isFinite()) {
            "Năm landmark nguồn gần như trùng nhau; không thể căn chỉnh."
        }
        val a = numeratorA / denominator
        val b = numeratorB / denominator
        val translateX = tx - a * sx + b * sy
        val translateY = ty - b * sx - a * sy
        val values = doubleArrayOf(a, b, translateX, translateY)
        require(values.all { it.isFinite() && abs(it) < 1e7 }) {
            "Không tính được ma trận căn chỉnh ổn định."
        }
        return Matrix2x3(
            a.toFloat(), (-b).toFloat(), translateX.toFloat(),
            b.toFloat(), a.toFloat(), translateY.toFloat()
        )
    }
}