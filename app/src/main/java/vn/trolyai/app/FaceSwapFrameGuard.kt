package vn.trolyai.app

import java.io.IOException

/**
 * Prevents a seemingly successful export when a selected face silently drops
 * out of tracking or is not swapped in any decoded frame.
 */
internal object FaceSwapFrameGuard {
    @Throws(IOException::class)
    fun requireAllSelectedFacesSwapped(
        result: AlphaFaceVideoFrameProcessor.FrameResult,
        expectedFaceCount: Int
    ) {
        if (expectedFaceCount <= 0 || result.swappedTrackIds.size != expectedFaceCount) {
            throw IOException(
                "Không hoán đổi đủ khuôn mặt đã chọn trong khung hình " +
                    "(${result.swappedTrackIds.size}/$expectedFaceCount); đã dừng để tránh xuất video không hoàn chỉnh."
            )
        }
    }
}
