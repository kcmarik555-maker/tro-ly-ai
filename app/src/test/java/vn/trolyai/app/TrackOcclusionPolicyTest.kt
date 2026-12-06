package vn.trolyai.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TrackOcclusionPolicyTest {
    @Test
    fun retainsIdentityAcrossBriefOcclusionAtThirtyFps() {
        assertFalse(TrackOcclusionPolicy.shouldExpire(20, 1_000L, 1_666L))
    }

    @Test
    fun retainsIdentityAcrossBriefOcclusionAtSixtyFps() {
        assertFalse(TrackOcclusionPolicy.shouldExpire(50, 1_000L, 1_833L))
    }

    @Test
    fun expiresAfterTimeLimitEvenWhenFrameCountIsLow() {
        assertTrue(TrackOcclusionPolicy.shouldExpire(5, 1_000L, 2_001L))
    }

    @Test
    fun hardFrameLimitProtectsAgainstStalledTimestamps() {
        assertTrue(TrackOcclusionPolicy.shouldExpire(121, 1_000L, 1_000L))
    }

    @Test
    fun backwardTimestampExpiresTrackSafely() {
        assertTrue(TrackOcclusionPolicy.shouldExpire(1, 2_000L, 1_999L))
    }

    @Test
    fun visibleTrackNeverExpires() {
        assertFalse(TrackOcclusionPolicy.shouldExpire(0, 1_000L, 50_000L))
    }
}
