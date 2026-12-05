package vn.trolyai.app

import java.io.IOException

/**
 * Accounts for every selected track on every frame. A short detector miss is
 * tolerated while the tracker retains the identity; export fails once a track
 * expires or the result cannot account for every selected face.
 */
internal object FaceSwapFrameGuard {
    @Throws(IOException::class)
    fun requireAllSelectedFacesSwapped(
        result: AlphaFaceVideoFrameProcessor.FrameResult,
        expectedFaceCount: Int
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
            accountedIds.size != expectedFaceCount ||
            swapped.size + temporarilyLost.size != expectedFaceCount
        ) {
            throw IOException(
                "Không còn theo dõi đủ khuôn mặt đã chọn " +
                    "(${accountedIds.size}/$expectedFaceCount); đã dừng để tránh đổi nhầm người hoặc xuất video thiếu."
            )
        }
    }
}
