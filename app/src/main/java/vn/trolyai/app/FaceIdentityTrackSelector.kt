package vn.trolyai.app

/**
 * Locks video processing to the identity selected in a reference frame.
 * Each new frame is matched against the fixed reference embedding. When the
 * match is weak or ambiguous, the selector returns null so no other person is
 * accidentally swapped. It does not silently drift its reference over time.
 */
internal class FaceIdentityTrackSelector(
    referenceEmbedding: FloatArray,
    private val minimumSimilarity: Float,
    private val minimumMargin: Float = 0.05f
) {
    private val reference = referenceEmbedding.copyOf()

    init {
        require(reference.size == ArcFacePreprocessor.EMBEDDING_SIZE)
        require(reference.all { it.isFinite() })
        require(minimumSimilarity in -1f..1f)
        require(minimumMargin in 0f..2f)
        // Normalize once so the selector is independent of caller conventions.
        val normalized = ArcFacePreprocessor.normalizeEmbedding(reference)
        normalized.copyInto(reference)
    }

    fun selectFrameFace(frameEmbeddings: List<FloatArray>): FaceIdentityMatcher.Match? =
        FaceIdentityMatcher.bestMatch(
            reference = reference,
            candidates = frameEmbeddings,
            minimumSimilarity = minimumSimilarity,
            minimumMargin = minimumMargin
        )
}
