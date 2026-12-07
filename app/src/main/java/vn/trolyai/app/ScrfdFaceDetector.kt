package vn.trolyai.app

import android.graphics.Bitmap
import java.io.File
import org.opencv.core.Mat

/**
 * SCRFD 2.5G inference adapter.
 *
 * The model is expected to be the pinned FaceFusion SCRFD graph whose input
 * is named "input" and whose nine outputs are named "0".."8" in head order:
 * three score maps, three box-distance maps, then three landmark maps.
 */
internal class ScrfdFaceDetector(
    modelFile: File,
    private val canvasWidth: Int = 640,
    private val canvasHeight: Int = 640,
    private val scoreThreshold: Float = 0.5f,
    private val nmsThreshold: Float = 0.4f,
    intraOpThreads: Int = 2,
    preferNnapi: Boolean = true
) : AutoCloseable {
    private val model = OnnxModelSession(modelFile, intraOpThreads, preferNnapi)

    init {
        try {
            require(canvasWidth > 0 && canvasHeight > 0 &&
                canvasWidth % 32 == 0 && canvasHeight % 32 == 0) {
                "Kích thước SCRFD phải chia hết cho 32."
            }
            require(scoreThreshold in 0f..1f && nmsThreshold in 0f..1f)
            val expectedOutputs = OUTPUT_NAMES.toSet()
            require(model.inputNames() == setOf(INPUT_NAME)) {
                "Không đúng mô hình SCRFD: đầu vào phải là '$INPUT_NAME'."
            }
            require(model.outputNames() == expectedOutputs) {
                "Không đúng mô hình SCRFD 2.5G: cần 9 đầu ra 0..8, nhận: ${model.outputNames().joinToString()}."
            }
        } catch (error: Exception) {
            model.close()
            throw error
        }
    }

    @Synchronized
    fun detect(bitmap: Bitmap): List<ScrfdDecoder.Detection> =
        decode(ScrfdPreprocessor.prepare(bitmap, canvasWidth, canvasHeight))

    /** Avoids allocating an Android Bitmap for each decoded video frame. */
    @Synchronized
    fun detect(frameBgr: Mat): List<ScrfdDecoder.Detection> =
        decode(ScrfdPreprocessor.prepare(frameBgr, canvasWidth, canvasHeight))

    private fun decode(prepared: ScrfdPreprocessor.PreparedInput): List<ScrfdDecoder.Detection> {
        val outputsByName = model.runSingleFloatInput(
            inputName = INPUT_NAME,
            data = prepared.nchw,
            shape = longArrayOf(1, 3, canvasHeight.toLong(), canvasWidth.toLong()),
            expectedOutputNames = OUTPUT_NAMES
        )
        val outputs = OUTPUT_NAMES.map { name ->
            outputsByName[name] ?: error("Thiếu đầu ra SCRFD '$name'.")
        }
        return ScrfdDecoder.decode(
            outputs = outputs,
            inputWidth = prepared.canvasWidth,
            inputHeight = prepared.canvasHeight,
            resizedWidth = prepared.resizedWidth,
            resizedHeight = prepared.resizedHeight,
            originalWidth = prepared.originalWidth,
            originalHeight = prepared.originalHeight,
            scoreThreshold = scoreThreshold,
            nmsThreshold = nmsThreshold
        )
    }

    fun describeModel(): String =
        "SCRFD 2.5G | ${model.executionBackendDescription()} | input=$INPUT_NAME | outputs=${OUTPUT_NAMES.joinToString()} | " +
            "${canvasWidth}x$canvasHeight | score≥$scoreThreshold"

    override fun close() = model.close()

    companion object {
        private const val INPUT_NAME = "input"
        private val OUTPUT_NAMES = (0..8).map { it.toString() }
    }
}
