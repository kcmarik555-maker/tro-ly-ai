package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceMaskAlphaTest {
    @Test fun centerIsOpaqueAndFarOutsideIsTransparent() {
        val mask = FaceMaskAlpha.create(256, 256, 128.0, 132.0, 91.0, 112.0, 24.0)
        assertEquals(255, mask[132 * 256 + 128].toInt() and 0xff)
        assertEquals(0, mask[0].toInt() and 0xff)
    }

    @Test fun featherIsMonotonicAcrossEllipseBoundary() {
        val mask = FaceMaskAlpha.create(256, 256, 128.0, 128.0, 80.0, 80.0, 24.0)
        val values = (128..220).map { x -> mask[128 * 256 + x].toInt() and 0xff }
        assertTrue(values.zipWithNext().all { (a, b) -> a >= b })
        assertTrue(values.any { it in 1..254 })
        assertEquals(255, values[0])
        assertEquals(0, values.last())
    }

    @Test fun rejectsInvalidGeometry() {
        try {
            FaceMaskAlpha.create(0, 10, 5.0, 5.0, 4.0, 4.0, 2.0)
            throw AssertionError("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
            // expected
        }
    }
}
