package vn.trolyai.app

import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceTrackTimestampPolicyTest {
    @Test
    fun acceptsFirstTimestamp() {
        FaceTrackTimestampPolicy.requireNonDecreasing(null, 0L)
    }

    @Test
    fun acceptsIncreasingAndEqualTimestamps() {
        FaceTrackTimestampPolicy.requireNonDecreasing(100L, 101L)
        FaceTrackTimestampPolicy.requireNonDecreasing(100L, 100L)
    }

    @Test
    fun rejectsNegativeTimestamp() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceTrackTimestampPolicy.requireNonDecreasing(null, -1L)
        }
    }

    @Test
    fun rejectsBackwardsTimestampWithClearReason() {
        val failure = assertThrows(IllegalArgumentException::class.java) {
            FaceTrackTimestampPolicy.requireNonDecreasing(1_200L, 900L)
        }
        assertTrue(failure.message!!.contains("1200 ms"))
        assertTrue(failure.message!!.contains("900 ms"))
    }
}
