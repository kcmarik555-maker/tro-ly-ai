package vn.trolyai.app

/**
 * Adapts a non-decreasing media presentation timeline to MediaPipe's
 * strictly-increasing VIDEO timestamp contract. Original PTS values remain
 * untouched for muxing and audio/video synchronization.
 */
internal class MediaPipeTimestampSequencer {
    private var lastSourceTimestampMs = -1L
    private var lastSubmittedTimestampMs = -1L

    @Synchronized
    fun next(sourceTimestampMs: Long): Long {
        require(sourceTimestampMs >= 0L) { "Timestamp nguồn không được âm." }
        require(sourceTimestampMs >= lastSourceTimestampMs) {
            "Timestamp nguồn đi lùi; không thể tiếp tục theo dõi video an toàn."
        }
        check(lastSubmittedTimestampMs < Long.MAX_VALUE) {
            "Timestamp MediaPipe đã vượt giới hạn."
        }
        val next = maxOf(sourceTimestampMs, lastSubmittedTimestampMs + 1L)
        lastSourceTimestampMs = sourceTimestampMs
        lastSubmittedTimestampMs = next
        return next
    }
}
