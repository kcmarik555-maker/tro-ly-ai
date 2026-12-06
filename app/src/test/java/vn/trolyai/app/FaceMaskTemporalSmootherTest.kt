package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class FaceMaskTemporalSmootherTest {
    @Test fun firstMaskPassesThroughAndIsCopied() {
        val input = byteArrayOf(0.toByte(), 100.toByte(), 255.toByte())
        val result = FaceMaskTemporalSmoother().smooth(input)
        assertArrayEquals(input, result)
        result[0] = 55.toByte()
        assertEquals(0, input[0].toInt() and 0xff)
    }

    @Test fun smoothsSmallPixelFluctuationsInCropSpace() {
        val smoother = FaceMaskTemporalSmoother(currentWeight = 0.5f)
        smoother.smooth(byteArrayOf(100.toByte(), 120.toByte(), 140.toByte()))
        val result = smoother.smooth(byteArrayOf(110.toByte(), 130.toByte(), 150.toByte()))
        assertArrayEquals(byteArrayOf(105.toByte(), 125.toByte(), 145.toByte()), result)
    }

    @Test fun acceptsLargeOcclusionChangesImmediatelyWithoutGhosting() {
        val smoother = FaceMaskTemporalSmoother(currentWeight = 0.5f)
        smoother.smooth(byteArrayOf(255.toByte(), 255.toByte(), 0.toByte()))
        val result = smoother.smooth(byteArrayOf(0.toByte(), 255.toByte(), 255.toByte()))
        assertArrayEquals(byteArrayOf(0.toByte(), 255.toByte(), 255.toByte()), result)
    }

    @Test fun resetsAfterTrackGap() {
        val smoother = FaceMaskTemporalSmoother()
        smoother.smooth(byteArrayOf(0.toByte(), 0.toByte(), 0.toByte()))
        smoother.reset()
        val current = byteArrayOf(255.toByte(), 120.toByte(), 10.toByte())
        assertArrayEquals(current, smoother.smooth(current))
    }

    @Test fun sizeChangeStartsNewMaskHistory() {
        val smoother = FaceMaskTemporalSmoother()
        smoother.smooth(byteArrayOf(10.toByte(), 20.toByte()))
        val current = byteArrayOf(200.toByte(), 210.toByte(), 220.toByte())
        assertArrayEquals(current, smoother.smooth(current))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsEmptyMask() {
        FaceMaskTemporalSmoother().smooth(byteArrayOf())
    }
}
