package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class FaceLandmarkScalerTest {
    @Test fun scalesBothAxesIndependently() {
        val points = listOf(
            FaceAlignment.Point(100f, 50f),
            FaceAlignment.Point(640f, 360f)
        )
        val scaled = FaceLandmarkScaler.scale(points, 1280, 720, 1920, 1080)
        assertEquals(150f, scaled[0].x, 1e-4f)
        assertEquals(75f, scaled[0].y, 1e-4f)
        assertEquals(960f, scaled[1].x, 1e-4f)
        assertEquals(540f, scaled[1].y, 1e-4f)
    }

    @Test fun handlesDifferentRoundedAxisRatios() {
        val scaled = FaceLandmarkScaler.scale(
            listOf(FaceAlignment.Point(1279f, 719f)),
            1280, 720, 1600, 900
        ).single()
        assertEquals(1598.75f, scaled.x, 1e-3f)
        assertEquals(898.75f, scaled.y, 1e-3f)
    }

    @Test fun rejectsInvalidDimensions() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceLandmarkScaler.scale(emptyList(), 0, 720, 1920, 1080)
        }
    }

    @Test fun rejectsNonFiniteLandmarks() {
        assertThrows(IllegalArgumentException::class.java) {
            FaceLandmarkScaler.scale(
                listOf(FaceAlignment.Point(Float.NaN, 1f)),
                1280, 720, 1920, 1080
            )
        }
    }
}
