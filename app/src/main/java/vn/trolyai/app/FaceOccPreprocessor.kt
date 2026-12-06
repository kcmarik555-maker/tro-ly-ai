package vn.trolyai.app

/**
 * Experimental FaceOcc input contract.
 *
 * FaceOcc expects RGB NCHW float input normalized with ImageNet mean/std.
 * This adapter accepts the app's 256x256 BGR crop convention. It is not yet
 * wired into the swap pipeline: FaceOcc's canonical alignment differs from
 * AlphaFace's crop path and must be validated before production use.
 */
internal object FaceOccPreprocessor {
    const val INPUT_SIZE = 256
    const val INPUT_ELEMENTS = INPUT_SIZE * INPUT_SIZE
    const val INPUT_NAME = "image"

    private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

    /** Converts interleaved BGR bytes into RGB, ImageNet-normalized [1,3,256,256]. */
    fun inputNchwFromBgr(width: Int, height: Int, bgr: ByteArray): FloatArray {
        require(width == INPUT_SIZE && height == INPUT_SIZE) {
            "FaceOcc cần ảnh đầu vào 256×256."
        }
        require(bgr.size == Math.multiplyExact(INPUT_ELEMENTS, 3)) {
            "Số byte BGR không khớp kích thước FaceOcc."
        }

        val output = FloatArray(INPUT_ELEMENTS * 3)
        for (pixel in 0 until INPUT_ELEMENTS) {
            val offset = pixel * 3
            val blue = (bgr[offset].toInt() and 0xff) / 255f
            val green = (bgr[offset + 1].toInt() and 0xff) / 255f
            val red = (bgr[offset + 2].toInt() and 0xff) / 255f
            output[pixel] = (red - MEAN[0]) / STD[0]
            output[INPUT_ELEMENTS + pixel] = (green - MEAN[1]) / STD[1]
            output[INPUT_ELEMENTS * 2 + pixel] = (blue - MEAN[2]) / STD[2]
        }
        return output
    }
}
