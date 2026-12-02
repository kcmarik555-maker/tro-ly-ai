package vn.trolyai.app

/**
 * AlphaFace 256 input packing, matching FaceFusion's prepare_crop_frame for
 * model metadata mean=[0,0,0], std=[1,1,1].
 *
 * Input pixels are interleaved BGR bytes (the same convention as OpenCV frames).
 * The model receives RGB, float32, [1,3,256,256], values in [0,1].
 */
internal object AlphaFacePreprocessor {
    const val CROP_SIZE = 256
    const val EMBEDDING_SIZE = 512

    fun targetNchwFromBgr(width: Int, height: Int, bgr: ByteArray): FloatArray {
        require(width == CROP_SIZE && height == CROP_SIZE) {
            "AlphaFace cần ảnh đích 256×256."
        }
        require(bgr.size == Math.multiplyExact(Math.multiplyExact(width, height), 3)) {
            "Số byte ảnh BGR không khớp kích thước."
        }
        val plane = width * height
        val output = FloatArray(plane * 3)
        for (pixel in 0 until plane) {
            val offset = pixel * 3
            output[pixel] = (bgr[offset + 2].toInt() and 0xff) / 255f
            output[plane + pixel] = (bgr[offset + 1].toInt() and 0xff) / 255f
            output[plane * 2 + pixel] = (bgr[offset].toInt() and 0xff) / 255f
        }
        return output
    }

    /**
     * AlphaFace consumes the raw ArcFace embedding (not L2-normalized).
     * Validate and copy it into [1,512] order without changing its values.
     */
    fun sourceEmbedding512(rawEmbedding: FloatArray): FloatArray {
        require(rawEmbedding.size == EMBEDDING_SIZE) {
            "AlphaFace cần vector danh tính 512 chiều."
        }
        require(rawEmbedding.all { it.isFinite() }) {
            "Vector danh tính chứa giá trị không hữu hạn."
        }
        return rawEmbedding.copyOf()
    }
}
