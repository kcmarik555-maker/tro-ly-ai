package vn.trolyai.app

/**
 * Maximum-weight one-to-one assignment with an explicit unmatched option.
 * Null/non-finite/non-positive entries are forbidden associations.
 */
internal object FaceTrackAssignment {
    fun solve(scores: List<List<Float?>>): IntArray {
        val rowCount = scores.size
        if (rowCount == 0) return IntArray(0)
        val detectionCount = scores.first().size
        require(scores.all { it.size == detectionCount }) { "Score matrix must be rectangular." }

        // Add one dummy column per track so every track may remain unmatched.
        val columnCount = detectionCount + rowCount
        val costs = Array(rowCount) { row ->
            DoubleArray(columnCount) { column ->
                if (column >= detectionCount) {
                    0.0
                } else {
                    val score = scores[row][column]
                    if (score != null && score.isFinite() && score > 0f) {
                        -score.toDouble()
                    } else {
                        FORBIDDEN_COST
                    }
                }
            }
        }

        // Hungarian algorithm for rows <= columns (1-based potentials).
        val u = DoubleArray(rowCount + 1)
        val v = DoubleArray(columnCount + 1)
        val p = IntArray(columnCount + 1)
        val way = IntArray(columnCount + 1)
        for (i in 1..rowCount) {
            p[0] = i
            var j0 = 0
            val minv = DoubleArray(columnCount + 1) { Double.POSITIVE_INFINITY }
            val used = BooleanArray(columnCount + 1)
            do {
                used[j0] = true
                val i0 = p[j0]
                var delta = Double.POSITIVE_INFINITY
                var j1 = 0
                for (j in 1..columnCount) {
                    if (used[j]) continue
                    val cur = costs[i0 - 1][j - 1] - u[i0] - v[j]
                    if (cur < minv[j]) {
                        minv[j] = cur
                        way[j] = j0
                    }
                    if (minv[j] < delta) {
                        delta = minv[j]
                        j1 = j
                    }
                }
                for (j in 0..columnCount) {
                    if (used[j]) {
                        u[p[j]] += delta
                        v[j] -= delta
                    } else {
                        minv[j] -= delta
                    }
                }
                j0 = j1
            } while (p[j0] != 0)

            do {
                val j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
            } while (j0 != 0)
        }

        val result = IntArray(rowCount) { -1 }
        for (j in 1..columnCount) {
            val row = p[j] - 1
            val column = j - 1
            if (row in 0 until rowCount && column in 0 until detectionCount) {
                val score = scores[row][column]
                if (score != null && score.isFinite() && score > 0f) result[row] = column
            }
        }
        return result
    }

    private const val FORBIDDEN_COST = 1.0e9
}
