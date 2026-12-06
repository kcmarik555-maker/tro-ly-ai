package vn.trolyai.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SceneCutDetectorTest {
    @Test
    fun firstFrameEstablishesBaselineAndUnchangedSceneIsNotACut() {
        val detector = SceneCutDetector()
        val frame = IntArray(144) { (it * 17) % 256 }

        assertFalse(detector.observe(frame))
        assertFalse(detector.observe(frame.copyOf()))
    }

    @Test
    fun strongLumaAndHistogramChangeIsDetectedAsSceneCut() {
        val detector = SceneCutDetector()
        assertFalse(detector.observe(IntArray(144) { 20 }))
        assertTrue(detector.observe(IntArray(144) { 130 }))
    }

    @Test
    fun spatialRearrangementWithSameHistogramIsNotTreatedAsSceneCut() {
        val detector = SceneCutDetector()
        val first = IntArray(144) { if (it % 2 == 0) 20 else 220 }
        val second = IntArray(144) { if (it % 2 == 0) 220 else 20 }

        assertFalse(detector.observe(first))
        assertFalse(detector.observe(second))
    }

    @Test
    fun gradualSmallBrightnessChangeDoesNotTriggerCut() {
        val detector = SceneCutDetector()
        assertFalse(detector.observe(IntArray(144) { 80 }))
        assertFalse(detector.observe(IntArray(144) { 95 }))
        assertFalse(detector.observe(IntArray(144) { 110 }))
    }

    @Test
    fun cutDoesNotReplacePreviousSceneBaseline() {
        val detector = SceneCutDetector()
        assertFalse(detector.observe(IntArray(144) { 10 }))
        assertTrue(detector.observe(IntArray(144) { 240 }))
        assertTrue(detector.observe(IntArray(144) { 240 }))
    }

    @Test
    fun resetAllowsAUserSelectedNewSegmentToEstablishItsOwnBaseline() {
        val detector = SceneCutDetector()
        assertFalse(detector.observe(IntArray(144) { 20 }))
        detector.reset()
        assertFalse(detector.observe(IntArray(144) { 240 }))
        assertFalse(detector.observe(IntArray(144) { 240 }))
    }
}
