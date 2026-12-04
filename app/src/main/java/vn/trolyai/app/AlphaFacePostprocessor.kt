package vn.trolyai.app

import kotlin.math.roundToInt

/**
 * Converts FaceFusion AlphaFace's RGB float NCHW output ([1,3,256,256])
 * into interleaved OpenCV BGR8 bytes. FaceFusion clips AlphaFace output
 * to [0,1] before converting RGB back to BGR.
 */
internal object AlphaFacePostprocessor {
    private const val WIDTH = AlphaFacePreprocessor.CROP_SIZE
    private const val HEIGHT = AlphaFacePreprocessor.CROP_SIZE
    private const val PLANE = WIDTH * HEIGHT
    private const val ELEMENTS = PLANE * 3

    fun outputRgbNchwToBgr8(output: FloatArray): ByteArray {
        require(output.size == ELEMENTS) {
            "AlphaFace output cần $ELEMENTS phần tử RGB NCHW."
        }
        require(output.all { it.isFinite() }) {
            "AlphaFace output chứa giá trị không hữu hạn."
        }
        val bgr = ByteArray(ELEMENTS)
        for (pixel in 0 until PLANE) {
            val red = (output[pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val green = (output[PLANE + pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val blue = (output[PLANE * 2 + pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val offset = pixel * 3
            bgr[offset] = blue.toByte()
            bgr[offset + 1] = green.toByte()
            bgr[offset + 2] = red.toByte()
        }
        return bgr
    }
}
