package vn.trolyai.app

import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Runtime adapter for the pinned FaceOcc ONNX contract.
 *
 * Accepts a 256x256 BGR crop, applies canonical RGB/ImageNet preprocessing,
 * and returns the model's raw [1,1,256,256] visible-face logits. It deliberately
 * does not align, threshold, smooth, or composite: callers must supply the
 * canonical FaceOcc crop and project its logits into AlphaFace coordinates.
 */
internal class FaceOccSegmenter(
    modelFile: File,
    intraOpThreads: Int = 2,
    preferNnapi: Boolean = true
) : AutoCloseable {
    private val model = OnnxModelSession(modelFile, intraOpThreads, preferNnapi)
    private val closed = AtomicBoolean(false)

    init {
        try {
            require(model.inputNames() == setOf(INPUT_NAME)) {
                "FaceOcc cần đúng đầu vào '$INPUT_NAME'."
            }
            require(model.outputNames() == setOf(OUTPUT_NAME)) {
                "FaceOcc cần đúng đầu ra '$OUTPUT_NAME'."
            }
            model.requireFloatTensorContract(
                INPUT_NAME, longArrayOf(1, 3, 256, 256), input = true
            )
            model.requireFloatTensorContract(
                OUTPUT_NAME, longArrayOf(1, 1, 256, 256), input = false
            )
        } catch (failure: Throwable) {
            runCatching { model.close() }
            throw failure
        }
    }

    /** Returns raw logits; positive means visible face, zero/negative means background. */
    @Synchronized
    fun segmentBgr(cropBgr: ByteArray): FloatArray {
        check(!closed.get()) { "FaceOcc session đã đóng." }
        val normalized = FaceOccPreprocessor.inputNchwFromBgr(256, 256, cropBgr)
        val output = model.runSingleFloatInput(
            inputName = INPUT_NAME,
            data = FloatBuffer.wrap(normalized),
            shape = longArrayOf(1, 3, 256, 256),
            expectedOutputNames = listOf(OUTPUT_NAME)
        )[OUTPUT_NAME] ?: error("FaceOcc không trả logits.")
        require(output.size == FaceOccPostprocessor.MASK_ELEMENTS) {
            "FaceOcc trả ${output.size} logits, cần ${FaceOccPostprocessor.MASK_ELEMENTS}."
        }
        require(output.all { it.isFinite() }) {
            "FaceOcc trả logits không hữu hạn."
        }
        return output
    }

    fun describeModel(): String =
        "FaceOcc visible-face segmentation | ${model.executionBackendDescription()} | input=$INPUT_NAME [1,3,256,256] | output=$OUTPUT_NAME [1,1,256,256]"

    override fun close() {
        if (closed.compareAndSet(false, true)) model.close()
    }

    companion object {
        private const val INPUT_NAME = "input"
        private const val OUTPUT_NAME = "logits"
    }
}
