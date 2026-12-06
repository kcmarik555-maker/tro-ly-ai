package vn.trolyai.app

/**
 * Validates the presentation-time sequence supplied by a decoder.
 * Equal timestamps are allowed for duplicate-time frames; backwards time is
 * rejected so a decoder seek/loop cannot reuse stale face identities.
 */
internal object FaceTrackTimestampPolicy {
    fun requireNonDecreasing(previousTimestampMs: Long?, currentTimestampMs: Long) {
        require(currentTimestampMs >= 0L) { "Timestamp video không được âm." }
        require(previousTimestampMs == null || currentTimestampMs >= previousTimestampMs) {
            "Timestamp video bị lùi từ $previousTimestampMs ms về $currentTimestampMs ms; đã dừng để tránh ghép nhầm danh tính khuôn mặt."
        }
    }
}
