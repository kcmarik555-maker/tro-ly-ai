package vn.trolyai.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ScrfdDecoderTest {
    private fun emptyOutputs(): MutableList<FloatArray> {
        val counts = listOf(32, 8, 2) // 32x32 input, strides 8/16/32, two anchors
        return buildList {
            counts.forEach { add(FloatArray(it)) }
            counts.forEach { add(FloatArray(it * 4)) }
            counts.forEach { add(FloatArray(it * 10)) }
        }.toMutableList()
    }

    @Test
    fun decodesBoxesAndFiveLandmarksAndMapsBackToOriginalSize() {
        val outputs = emptyOutputs()
        outputs[0][0] = 0.9f
        outputs[3][0] = 1f
        outputs[3][1] = 1f
        outputs[3][2] = 2f
        outputs[3][3] = 2f
        for (i in 0 until 5) {
            outputs[6][i * 2] = (i + 1).toFloat()
            outputs[6][i * 2 + 1] = (i + 2).toFloat()
        }

        val result = ScrfdDecoder.decode(
            outputs, 32, 32, 16, 16, 32, 32,
            scoreThreshold = 0.5f
        )

        assertEquals(1, result.size)
        assertEquals(0.9f, result[0].score, 0.0001f)
        assertEquals(-16f, result[0].box[0], 0.0001f)
        assertEquals(-16f, result[0].box[1], 0.0001f)
        assertEquals(32f, result[0].box[2], 0.0001f)
        assertEquals(32f, result[0].box[3], 0.0001f)
        assertEquals(5, result[0].landmarks.size)
        assertEquals(16f, result[0].landmarks[0].x, 0.0001f)
        assertEquals(32f, result[0].landmarks[0].y, 0.0001f)
    }

    @Test
    fun suppressesDuplicateAnchorsAndKeepsHighestScore() {
        val outputs = emptyOutputs()
        outputs[0][0] = 0.9f
        outputs[0][1] = 0.8f
        for (anchor in 0..1) {
            val offset = anchor * 4
            outputs[3][offset] = 2f
            outputs[3][offset + 1] = 2f
            outputs[3][offset + 2] = 2f
            outputs[3][offset + 3] = 2f
        }

        val result = ScrfdDecoder.decode(outputs, 32, 32, 32, 32, 32, 32)

        assertEquals(1, result.size)
        assertEquals(0.9f, result.single().score, 0.0001f)
    }

    @Test
    fun decodesNonOriginAnchorUsingFaceFusionXyGridOrder() {
        val outputs = emptyOutputs()
        // On a 32x32 canvas, stride 8 has a 4x4 grid. FaceFusion's
        // mgrid[:width,:height] + stack(y,x) maps row=1,col=2 to x=16,y=8.
        val anchorIndex = ((1 * 4) + 2) * 2
        outputs[0][anchorIndex] = 0.95f
        val boxOffset = anchorIndex * 4
        outputs[3][boxOffset] = 1f
        outputs[3][boxOffset + 1] = 1f
        outputs[3][boxOffset + 2] = 1f
        outputs[3][boxOffset + 3] = 1f

        val result = ScrfdDecoder.decode(outputs, 32, 32, 32, 32, 32, 32)

        assertEquals(1, result.size)
        assertEquals(8f, result.single().box[0], 0.0001f)
        assertEquals(0f, result.single().box[1], 0.0001f)
        assertEquals(24f, result.single().box[2], 0.0001f)
        assertEquals(16f, result.single().box[3], 0.0001f)
    }

    @Test
    fun rejectsUnexpectedTensorContract() {
        val outputs = emptyOutputs()
        outputs[0] = FloatArray(3)

        val error = runCatching {
            ScrfdDecoder.decode(outputs, 32, 32, 32, 32, 32, 32)
        }.exceptionOrNull()

        assertTrue(error is IllegalArgumentException)
    }

    @Test
    fun ignoresScoresBelowThreshold() {
        val outputs = emptyOutputs()
        outputs[0][0] = 0.49f

        val result = ScrfdDecoder.decode(
            outputs, 32, 32, 32, 32, 32, 32,
            scoreThreshold = 0.5f
        )

        assertTrue(result.isEmpty())
    }
}
