package vn.trolyai.app

import java.io.IOException

/**
 * Accounts for every selected track on every exported frame.
 *
 * A detector miss means the selected face was not swapped in this frame.
 * Until reliable occlusion-aware reconstruction exists, fail closed instead
 * of exporting an original-face flash or silently incomplete swap.
 */
internal object FaceSwapFrameGuard {
    @Throws(IOException::class)
    fun requireAllSelectedFacesSwapped(
        result: AlphaFaceVideoFrameProcessor.FrameResult,
        expectedFaceCount: Int,
        timestampMs: Long? = null
    ) {
        val swapped = result.swappedTrackIds
        val temporarilyLost = result.lostTrackIds
        val accountedIds = swapped.toSet() + temporarilyLost.toSet()
        val hasDuplicateOrOverlap =
            swapped.distinct().size != swapped.size ||
                temporarilyLost.distinct().size != temporarilyLost.size ||
                swapped.any { it in temporarilyLost }

        if (
            expectedFaceCount <= 0 ||
            hasDuplicateOrOverlap ||
            temporarilyLost.isNotEmpty() ||
            swapped.size != expectedFaceCount ||
            accountedIds.size != expectedFaceCount
        ) {
            val timeLabel = timestampMs?.let { " tại ${it} ms" } ?: ""
            val lostLabel = if (temporarilyLost.isEmpty()) "" else
                "; track bị mất: ${temporarilyLost.joinToString() }"
            throw IOException(
                "Không hoán đổi đủ khuôn mặt đã chọn$timeLabel " +
                    "(${swapped.size}/$expectedFaceCount)$lostLabel; đã dừng xuất để tránh nhấp nháy hoặc bỏ sót khuôn mặt."
            )
        }
    }
}
