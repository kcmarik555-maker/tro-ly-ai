package vn.trolyai.app

import org.opencv.core.Mat
import java.io.File
import java.nio.FloatBuffer

/**
 * AlphaFace 256 ONNX inference adapter.
 *
 * This stage performs neural face replacement in an aligned 256x256 crop.
 * It deliberately returns the raw RGB NCHW tensor: output value range,
 * compositing mask and inverse geometric warp must be validated against
 * real model outputs before converting it into a final photo.
 */
internal class AlphaFaceSwapper(
    modelFile: File,
    intraOpThreads: Int = 2,
    preferNnapi: Boolean = true
) : AutoCloseable {
    private val model = OnnxModelSession(modelFile, intraOpThreads, preferNnapi)

    init {
        try {
            require(model.inputNames() == setOf(TARGET_INPUT, SOURCE_INPUT)) {
                "AlphaFace cần đúng hai đầu vào '$TARGET_INPUT' và '$SOURCE_INPUT'."
            }
            require(model.outputNames() == setOf(OUTPUT_NAME)) {
                "AlphaFace cần đúng đầu ra '$OUTPUT_NAME'."
            }
            model.requireFloatTensorContract(
                TARGET_INPUT, longArrayOf(-1, 3, 256, 256), input = true
            )
            model.requireFloatTensorContract(
                SOURCE_INPUT, longArrayOf(-1, 512), input = true
            )
            // The ONNX graph declares output height/width symbolically. The
            // inference adapter verifies the concrete result is exactly 256x256.
            model.requireFloatTensorContract(
                OUTPUT_NAME, longArrayOf(-1, 3, -1, -1), input = false
            )
        } catch (error: Exception) {
            model.close()
            throw error
        }
    }

    data class Inference(
        /** Raw model output in RGB NCHW layout: [1,3,256,256]. */
        val outputNchw: FloatArray,
        val width: Int = AlphaFacePreprocessor.CROP_SIZE,
        val height: Int = AlphaFacePreprocessor.CROP_SIZE
    )

    /**
     * targetCropBgr must be a 256x256 aligned BGR OpenCV crop.
     * sourceEmbeddingRaw must be the raw 512D ArcFace W600K-R50 output,
     * not the normalized vector used for cosine similarity.
     */
    @Synchronized
    fun swapAlignedCrop(
        targetCropBgr: Mat,
        sourceEmbeddingRaw: FloatArray
    ): Inference {
        require(!targetCropBgr.empty()) { "Ảnh khuôn mặt đích rỗng." }
        require(targetCropBgr.cols() == AlphaFacePreprocessor.CROP_SIZE &&
            targetCropBgr.rows() == AlphaFacePreprocessor.CROP_SIZE) {
            "Ảnh khuôn mặt đích phải được căn chỉnh về 256×256."
        }
        require(targetCropBgr.channels() == 3) {
            "Ảnh khuôn mặt đích phải có 3 kênh BGR."
        }
        require(targetCropBgr.depth() == org.opencv.core.CvType.CV_8U) {
            "Ảnh khuôn mặt đích phải dùng dữ liệu 8-bit."
        }

        val pixels = ByteArray(256 * 256 * 3)
        val copied = targetCropBgr.get(0, 0, pixels)
        require(copied == pixels.size) {
            "Không đọc đủ dữ liệu ảnh khuôn mặt đích."
        }
        val target = AlphaFacePreprocessor.targetNchwFromBgr(256, 256, pixels)
        val source = AlphaFacePreprocessor.sourceEmbedding512(sourceEmbeddingRaw)

        val outputs = model.runNamedFloatInputs(
            inputs = mapOf(
                TARGET_INPUT to Pair(
                    FloatBuffer.wrap(target),
                    longArrayOf(1, 3, 256, 256)
                ),
                SOURCE_INPUT to Pair(
                    FloatBuffer.wrap(source),
                    longArrayOf(1, 512)
                )
            ),
            expectedOutputNames = listOf(OUTPUT_NAME)
        )
        val output = outputs[OUTPUT_NAME]
            ?: throw IllegalStateException("AlphaFace không trả tensor ảnh.")
        require(output.size == OUTPUT_ELEMENTS) {
            "AlphaFace trả ${output.size} phần tử, cần $OUTPUT_ELEMENTS cho [1,3,256,256]."
        }
        return Inference(output)
    }

    fun describeModel(): String =
        "AlphaFace 256 | ${model.executionBackendDescription()} | target=[1,3,256,256] | source=[1,512] | output=[1,3,256,256]"

    override fun close() = model.close()

    companion object {
        private const val TARGET_INPUT = "target"
        private const val SOURCE_INPUT = "source"
        private const val OUTPUT_NAME = "output"
        private const val OUTPUT_ELEMENTS = 3 * 256 * 256
    }
}
