package vn.trolyai.app

/**
 * Bounds how long a selected face identity may remain eligible for reacquisition.
 * A timestamp bound keeps behavior consistent across video frame rates; the frame
 * bound also protects against malformed or stalled presentation timestamps.
 */
internal object TrackOcclusionPolicy {
    fun shouldExpire(
        missedFrames: Int,
        lastSeenTimestampMs: Long,
        currentTimestampMs: Long,
        maxMissedFrames: Int = 120,
        maxGapMs: Long = 1_000L
    ): Boolean {
        require(missedFrames >= 0)
        require(lastSeenTimestampMs >= 0L && currentTimestampMs >= 0L)
        require(maxMissedFrames >= 0 && maxGapMs >= 0L)
        if (missedFrames == 0) return false
        if (missedFrames > maxMissedFrames) return true
        if (currentTimestampMs < lastSeenTimestampMs) return true
        return currentTimestampMs - lastSeenTimestampMs > maxGapMs
    }
}
