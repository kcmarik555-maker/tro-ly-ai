package vn.trolyai.app

import kotlin.math.roundToInt

/**
 * Validates AlphaFace's runtime output and converts RGB NCHW floats in [0,1]
 * into interleaved 8-bit BGR bytes for OpenCV.
 */
internal object AlphaFacePostprocessor {
    private const val SIZE = 256
    private const val PLANE = SIZE * SIZE
    private const val ELEMENTS = PLANE * 3

    fun toBgrBytes(shape: LongArray, output: FloatArray): ByteArray {
        require(shape.contentEquals(longArrayOf(1L, 3L, SIZE.toLong(), SIZE.toLong()))) {
            "AlphaFace trả shape ${shape.contentToString()}, cần đúng [1, 3, 256, 256]."
        }
        require(output.size == ELEMENTS && output.all { it.isFinite() }) {
            "AlphaFace trả số lượng phần tử sai hoặc chứa NaN/Infinity."
        }
        val bgr = ByteArray(ELEMENTS)
        for (pixel in 0 until PLANE) {
            val red = (output[pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val green = (output[PLANE + pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val blue = (output[2 * PLANE + pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val offset = pixel * 3
            bgr[offset] = blue.toByte()
            bgr[offset + 1] = green.toByte()
            bgr[offset + 2] = red.toByte()
        }
        return bgr
    }
}
