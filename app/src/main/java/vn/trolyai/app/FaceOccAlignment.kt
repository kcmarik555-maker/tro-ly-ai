package vn.trolyai.app

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Geometry-only reproduction of FaceOcc's five-point POS alignment.
 *
 * Landmark order: left eye centre, right eye centre, nose, left mouth,
 * right mouth. The 3D mean-face template must come from the exact upstream
 * similarity_Lm3D_all.mat asset; it is injected to prevent accidental use of
 * an incompatible ArcFace/InsightFace target template.
 *
 * Returns the source-image -> FaceOcc crop transform. Pixel resampling,
 * reflected borders and padded-region blur are deliberately separate.
 */
internal object FaceOccAlignment {
    data class Point2(val x: Double, val y: Double)
    data class Point3(val x: Double, val y: Double, val z: Double)

    data class Matrix2x3(
        val m00: Double, val m01: Double, val m02: Double,
        val m10: Double, val m11: Double, val m12: Double
    ) {
        fun map(point: Point2): Point2 = Point2(
            m00 * point.x + m01 * point.y + m02,
            m10 * point.x + m11 * point.y + m12
        )
    }

    /**
     * Reduces the canonical 68-point 3D mean face exactly as FaceOcc's
     * face_align/align.py does (1-based landmark indices converted to 0-based).
     * Output order is left eye centre, right eye centre, nose, left mouth,
     * right mouth. This helper does not load or approximate the MAT asset.
     */
    fun reduceMeanFace68(landmarks68: List<Point3>): List<Point3> {
        require(landmarks68.size == 68) {
            "Template 3D FaceOcc phải có đúng 68 landmark."
        }
        require(landmarks68.all {
            it.x.isFinite() && it.y.isFinite() && it.z.isFinite()
        }) { "Template 3D FaceOcc chứa giá trị không hữu hạn." }

        fun average(a: Int, b: Int): Point3 {
            val first = landmarks68[a]
            val second = landmarks68[b]
            return Point3(
                (first.x + second.x) / 2.0,
                (first.y + second.y) / 2.0,
                (first.z + second.z) / 2.0
            )
        }

        // Upstream indices: [31, 37, 40, 43, 46, 49, 55] (1-based),
        // then reorder the two eye centres before the nose and mouth corners.
        return listOf(
            average(36, 39),
            average(42, 45),
            landmarks68[30],
            landmarks68[48],
            landmarks68[54]
        )
    }

    /**
     * Mirrors upstream POS + process_img geometry:
     * flip source landmark y into bottom-left coordinates, fit the 3D
     * mean-face template to five 2D landmarks, then use
     * s=(||R1||+||R2||)/2 and scale=116/s to centre the 256px crop.
     */
    /** Uses the pinned canonical FaceOcc mean-face asset bundled with the app. */
    fun estimate(
        sourceTopLeft: List<Point2>,
        imageHeight: Int,
        targetSize: Int = 256,
        referenceScale: Double = 116.0
    ): Matrix2x3 = estimate(
        sourceTopLeft = sourceTopLeft,
        meanFace3d = FaceOccCanonicalTemplate.meanFace5,
        imageHeight = imageHeight,
        targetSize = targetSize,
        referenceScale = referenceScale
    )

    fun estimate(
        sourceTopLeft: List<Point2>,
        meanFace3d: List<Point3>,
        imageHeight: Int,
        targetSize: Int = 256,
        referenceScale: Double = 116.0
    ): Matrix2x3 {
        require(sourceTopLeft.size == 5 && meanFace3d.size == 5) {
            "FaceOcc cần đúng 5 landmark nguồn và 5 điểm template 3D."
        }
        require(imageHeight > 1 && targetSize > 0)
        require(referenceScale.isFinite() && referenceScale > 0.0)
        require(sourceTopLeft.all { it.x.isFinite() && it.y.isFinite() } &&
            meanFace3d.all { it.x.isFinite() && it.y.isFinite() && it.z.isFinite() }) {
            "Landmark FaceOcc chứa giá trị không hữu hạn."
        }

        val design = Array(10) { DoubleArray(8) }
        val observations = DoubleArray(10)
        for (i in 0 until 5) {
            val template = meanFace3d[i]
            val source = sourceTopLeft[i]
            val yBottomLeft = imageHeight - 1.0 - source.y
            design[2 * i][0] = template.x
            design[2 * i][1] = template.y
            design[2 * i][2] = template.z
            design[2 * i][3] = 1.0
            observations[2 * i] = source.x

            design[2 * i + 1][4] = template.x
            design[2 * i + 1][5] = template.y
            design[2 * i + 1][6] = template.z
            design[2 * i + 1][7] = 1.0
            observations[2 * i + 1] = yBottomLeft
        }

        val solution = solveLeastSquaresQr(design, observations)
        val r1 = sqrt(solution[0] * solution[0] +
            solution[1] * solution[1] + solution[2] * solution[2])
        val r2 = sqrt(solution[4] * solution[4] +
            solution[5] * solution[5] + solution[6] * solution[6])
        val fittedScale = (r1 + r2) / 2.0
        require(fittedScale.isFinite() && fittedScale > 1e-9) {
            "Không thể xác định tỉ lệ POS FaceOcc ổn định."
        }

        val scale = referenceScale / fittedScale
        val translateX = targetSize / 2.0 - solution[3] * scale
        val translateY = targetSize / 2.0 -
            (imageHeight - solution[7]) * scale
        val result = Matrix2x3(scale, 0.0, translateX, 0.0, scale, translateY)
        require(listOf(result.m00, result.m01, result.m02,
            result.m10, result.m11, result.m12).all { it.isFinite() && abs(it) < 1e7 }) {
            "Ma trận căn chỉnh FaceOcc không hữu hạn hoặc vượt giới hạn."
        }
        return result
    }

    /** Householder QR least-squares solver; rejects rank-deficient templates. */
    private fun solveLeastSquaresQr(
        input: Array<DoubleArray>,
        rhsInput: DoubleArray
    ): DoubleArray {
        val rows = input.size
        val columns = input.firstOrNull()?.size ?: 0
        require(rows >= columns && columns > 0 && rhsInput.size == rows)
        require(input.all { row -> row.size == columns && row.all { it.isFinite() } })
        require(rhsInput.all { it.isFinite() })

        val a = Array(rows) { input[it].copyOf() }
        val rhs = rhsInput.copyOf()
        for (k in 0 until columns) {
            var normSquared = 0.0
            for (i in k until rows) normSquared += a[i][k] * a[i][k]
            val norm = sqrt(normSquared)
            require(norm.isFinite() && norm > 1e-10) {
                "Template 3D FaceOcc suy biến; không thể giải POS."
            }
            val alpha = if (a[k][k] >= 0.0) -norm else norm
            val v = DoubleArray(rows - k) { a[k + it][k] }
            v[0] -= alpha
            var vNormSquared = 0.0
            for (value in v) vNormSquared += value * value
            require(vNormSquared.isFinite() && vNormSquared > 1e-20)
            val beta = 2.0 / vNormSquared

            for (j in k until columns) {
                var dot = 0.0
                for (i in k until rows) dot += v[i - k] * a[i][j]
                val factor = beta * dot
                for (i in k until rows) a[i][j] -= factor * v[i - k]
            }
            var rhsDot = 0.0
            for (i in k until rows) rhsDot += v[i - k] * rhs[i]
            val rhsFactor = beta * rhsDot
            for (i in k until rows) rhs[i] -= rhsFactor * v[i - k]
            a[k][k] = alpha
            for (i in k + 1 until rows) a[i][k] = 0.0
        }

        val solution = DoubleArray(columns)
        for (i in columns - 1 downTo 0) {
            var value = rhs[i]
            for (j in i + 1 until columns) value -= a[i][j] * solution[j]
            val diagonal = a[i][i]
            require(diagonal.isFinite() && abs(diagonal) > 1e-10) {
                "Template 3D FaceOcc không đủ hạng để giải POS."
            }
            solution[i] = value / diagonal
        }
        require(solution.all { it.isFinite() })
        return solution
    }
}
