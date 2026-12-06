package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class MediaPipeTimestampSequencerTest {
    @Test
    fun preservesStrictlyIncreasingSourceTimestamps() {
        val sequencer = MediaPipeTimestampSequencer()
        assertEquals(0L, sequencer.next(0L))
        assertEquals(33L, sequencer.next(33L))
        assertEquals(67L, sequencer.next(67L))
    }

    @Test
    fun advancesDuplicateSourceTimestampsByOneMillisecond() {
        val sequencer = MediaPipeTimestampSequencer()
        assertEquals(100L, sequencer.next(100L))
        assertEquals(101L, sequencer.next(100L))
        assertEquals(102L, sequencer.next(100L))
        assertEquals(103L, sequencer.next(103L))
    }

    @Test
    fun rejectsNegativeSourceTimestamp() {
        assertThrows(IllegalArgumentException::class.java) {
            MediaPipeTimestampSequencer().next(-1L)
        }
    }

    @Test
    fun rejectsSourceTimestampMovingBackwards() {
        val sequencer = MediaPipeTimestampSequencer()
        sequencer.next(100L)
        assertThrows(IllegalArgumentException::class.java) {
            sequencer.next(99L)
        }
    }
}
