package vn.trolyai.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class FaceMaskTemporalSmootherTest {
    @Test fun firstMaskPassesThroughAndIsCopied() {
        val input = byteArrayOf(0, 100, 255.toByte())
        val result = FaceMaskTemporalSmoother().smooth(input)
        assertArrayEquals(input, result)
        result[0] = 55
        assertEquals(0, input[0].toInt() and 0xff)
    }

    @Test fun smoothsSmallPixelFluctuationsInCropSpace() {
        val smoother = FaceMaskTemporalSmoother(currentWeight = 0.5f)
        smoother.smooth(byteArrayOf(100, 120, 140))
        val result = smoother.smooth(byteArrayOf(110, 130, 150))
        assertArrayEquals(byteArrayOf(105, 125, 145), result)
    }

    @Test fun acceptsLargeOcclusionChangesImmediatelyWithoutGhosting() {
        val smoother = FaceMaskTemporalSmoother(currentWeight = 0.5f)
        smoother.smooth(byteArrayOf(255.toByte(), 255.toByte(), 0))
        val result = smoother.smooth(byteArrayOf(0, 255.toByte(), 255.toByte()))
        assertArrayEquals(byteArrayOf(0, 255.toByte(), 255.toByte()), result)
    }

    @Test fun resetsAfterTrackGap() {
        val smoother = FaceMaskTemporalSmoother()
        smoother.smooth(byteArrayOf(0, 0, 0))
        smoother.reset()
        val current = byteArrayOf(255.toByte(), 120, 10)
        assertArrayEquals(current, smoother.smooth(current))
    }

    @Test fun sizeChangeStartsNewMaskHistory() {
        val smoother = FaceMaskTemporalSmoother()
        smoother.smooth(byteArrayOf(10, 20))
        val current = byteArrayOf(200, 210, 220)
        assertArrayEquals(current, smoother.smooth(current))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsEmptyMask() {
        FaceMaskTemporalSmoother().smooth(byteArrayOf())
    }
}
