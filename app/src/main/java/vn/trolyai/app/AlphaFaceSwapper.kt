package vn.trolyai.app

import org.opencv.core.CvType
import org.opencv.core.Mat
import java.io.File
import kotlin.math.roundToInt

/**
 * CPU AlphaFace 256 inference.
 * The caller supplies the raw (not L2-normalized) ArcFace W600K-R50 embedding.
 * Returned image is a new owned BGR Mat in the 256x256 aligned crop space.
 */
internal class AlphaFaceSwapper(
    modelFile: File,
    intraOpThreads: Int = 2
) : AutoCloseable {
    private val model = OnnxModelSession(modelFile, intraOpThreads)

    init {
        try {
            require(model.inputNames() == setOf(TARGET_INPUT, SOURCE_INPUT)) {
                "AlphaFace cần hai đầu vào '$TARGET_INPUT' và '$SOURCE_INPUT'."
            }
            require(model.outputNames() == setOf(OUTPUT_NAME)) {
                "AlphaFace cần đúng đầu ra '$OUTPUT_NAME'."
            }
        } catch (error: Exception) {
            model.close()
            throw error
        }
    }

    @Synchronized
    fun swapAlignedCrop(targetCropBgr: Mat, rawSourceEmbedding: FloatArray): Mat {
        require(!targetCropBgr.empty() && targetCropBgr.cols() == 256 &&
            targetCropBgr.rows() == 256 && targetCropBgr.type() == CvType.CV_8UC3) {
            "AlphaFace cần crop BGR 8-bit kích thước 256×256."
        }
        val pixels = ByteArray(256 * 256 * 3)
        val copied = targetCropBgr.get(0, 0, pixels)
        require(copied == pixels.size) { "Không đọc đủ pixel crop cho AlphaFace." }
        val targetTensor = AlphaFacePreprocessor.targetNchwFromBgr(256, 256, pixels)
        val sourceTensor = AlphaFacePreprocessor.sourceEmbedding512(rawSourceEmbedding)
        val (shape, output) = model.runTwoFloatInputs(
            firstName = TARGET_INPUT,
            firstData = targetTensor,
            firstShape = longArrayOf(1, 3, 256, 256),
            secondName = SOURCE_INPUT,
            secondData = sourceTensor,
            secondShape = longArrayOf(1, 512),
            outputName = OUTPUT_NAME
        )
        require(shape.contentEquals(longArrayOf(1L, 3L, 256L, 256L))) {
            "AlphaFace trả shape ${shape.contentToString()}, cần đúng [1, 3, 256, 256]."
        }
        require(output.size == 3 * 256 * 256 && output.all { it.isFinite() }) {
            "AlphaFace trả số lượng phần tử sai hoặc chứa NaN/Infinity."
        }
        val plane = 256 * 256
        val bgr = ByteArray(plane * 3)
        for (pixel in 0 until plane) {
            val red = (output[pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val green = (output[plane + pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val blue = (output[2 * plane + pixel].coerceIn(0f, 1f) * 255f).roundToInt()
            val offset = pixel * 3
            bgr[offset] = blue.toByte()
            bgr[offset + 1] = green.toByte()
            bgr[offset + 2] = red.toByte()
        }
        val result = Mat(256, 256, CvType.CV_8UC3)
        try {
            result.put(0, 0, bgr)
            return result
        } catch (error: Throwable) {
            result.release()
            throw error
        }
    }

    override fun close() = model.close()

    companion object {
        private const val TARGET_INPUT = "target"
        private const val SOURCE_INPUT = "source"
        private const val OUTPUT_NAME = "output"
    }
}
