package vn.trolyai.app

/**
 * Compares ArcFace unit embeddings to follow a selected identity across frames.
 * This is deliberately separate from geometric box tracking: callers must
 * supply embeddings produced from aligned faces in the current frame.
 */
internal object FaceIdentityMatcher {
    data class Match(
        val candidateIndex: Int,
        val cosineSimilarity: Float,
        val runnerUpSimilarity: Float?
    )

    fun cosineSimilarity(first: FloatArray, second: FloatArray): Float {
        require(first.size == ArcFacePreprocessor.EMBEDDING_SIZE &&
            second.size == ArcFacePreprocessor.EMBEDDING_SIZE) {
            "So sánh danh tính cần hai embedding 512 chiều."
        }
        require(first.all { it.isFinite() } && second.all { it.isFinite() }) {
            "Embedding chứa giá trị không hữu hạn."
        }
        var dot = 0.0
        var firstNorm = 0.0
        var secondNorm = 0.0
        for (i in first.indices) {
            val a = first[i].toDouble()
            val b = second[i].toDouble()
            dot += a * b
            firstNorm += a * a
            secondNorm += b * b
        }
        require(firstNorm > 1e-20 && secondNorm > 1e-20) {
            "Không thể so sánh embedding có norm bằng 0."
        }
        return (dot / kotlin.math.sqrt(firstNorm * secondNorm))
            .coerceIn(-1.0, 1.0).toFloat()
    }

    /**
     * Returns null when no candidate passes the configured similarity threshold
     * or when the top two candidates are too close to distinguish reliably.
     * Thresholds must be calibrated on representative device images.
     */
    fun bestMatch(
        reference: FloatArray,
        candidates: List<FloatArray>,
        minimumSimilarity: Float,
        minimumMargin: Float = 0.05f
    ): Match? {
        require(minimumSimilarity in -1f..1f)
        require(minimumMargin in 0f..2f)
        if (candidates.isEmpty()) return null
        val ranked = candidates.mapIndexed { index, embedding ->
            index to cosineSimilarity(reference, embedding)
        }.sortedByDescending { it.second }
        val best = ranked.first()
        val runnerUp = ranked.getOrNull(1)?.second
        if (best.second < minimumSimilarity) return null
        if (runnerUp != null && best.second - runnerUp < minimumMargin) return null
        return Match(best.first, best.second, runnerUp)
    }
}
