package vn.trolyai.app

import org.opencv.core.Mat
import java.io.File

/**
 * ArcFace W600K-R50 recognizer.
 * Returns a unit-length 512D vector for similarity matching; raw output is
 * kept separate because AlphaFace consumes a raw embedding in its own path.
 */
internal class ArcFaceRecognizer(
    modelFile: File,
    intraOpThreads: Int = 2,
    preferNnapi: Boolean = true
) : AutoCloseable {
    private val model = OnnxModelSession(modelFile, intraOpThreads, preferNnapi)

    init {
        try {
            require(model.inputNames() == setOf(INPUT_NAME)) {
                "ArcFace cần đúng đầu vào '$INPUT_NAME'."
            }
            require(model.outputNames() == setOf(OUTPUT_NAME)) {
                "ArcFace cần đúng đầu ra '$OUTPUT_NAME'."
            }
        } catch (error: Exception) {
            model.close()
            throw error
        }
    }

    /**
     * Raw ArcFace output for processors such as AlphaFace that explicitly
     * consume the unnormalized W600K-R50 feature vector.
     */
    @Synchronized
    fun embedRaw(frameBgr: Mat, landmarks: List<FaceAlignment.Point>): FloatArray {
        val prepared = ArcFacePreprocessor.prepare(frameBgr, landmarks)
        val output = model.runSingleFloatInput(
            inputName = INPUT_NAME,
            data = prepared.nchw,
            shape = longArrayOf(1, 3, 112, 112),
            expectedOutputNames = listOf(OUTPUT_NAME)
        )[OUTPUT_NAME] ?: error("ArcFace không trả embedding.")
        require(output.size == ArcFacePreprocessor.EMBEDDING_SIZE) {
            "ArcFace trả ${output.size} phần tử, cần 512."
        }
        require(output.all { it.isFinite() }) {
            "Embedding ArcFace chứa giá trị không hữu hạn."
        }
        return output
    }

    /** Unit-length vector for cosine similarity and identity matching. */
    @Synchronized
    fun embed(frameBgr: Mat, landmarks: List<FaceAlignment.Point>): FloatArray =
        ArcFacePreprocessor.normalizeEmbedding(embedRaw(frameBgr, landmarks))

    fun describeModel(): String =
        "ArcFace W600K-R50 | ${model.executionBackendDescription()} | input=$INPUT_NAME [1,3,112,112] | output=$OUTPUT_NAME [1,512]"

    override fun close() = model.close()

    companion object {
        private const val INPUT_NAME = "input"
        private const val OUTPUT_NAME = "output"
    }
}
