package vn.trolyai.app

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.FloatBuffer

/**
 * FaceFusion-compatible ArcFace W600K-R50 input preparation.
 *
 * Input is an OpenCV BGR frame with five SCRFD landmarks. FaceFusion aligns
 * to arcface_112_v2, divides pixel values by 127.5 then subtracts one, reverses
 * BGR to RGB, and packs NCHW FLOAT.
 */
internal object ArcFacePreprocessor {
    const val INPUT_SIZE = 112
    const val EMBEDDING_SIZE = 512

    data class PreparedInput(
        val nchw: FloatBuffer,
        val cropBgr: ByteArray
    )

    fun prepare(frameBgr: Mat, landmarks: List<FaceAlignment.Point>): PreparedInput {
        require(!frameBgr.empty()) { "Ảnh khung hình rỗng." }
        require(frameBgr.type() == CvType.CV_8UC3) {
            "ArcFace cần ảnh BGR 8-bit, 3 kênh."
        }
        val transform = FaceAlignment.estimateSimilarity(
            landmarks,
            FaceAlignment.arcFace112Template()
        )
        val affine = Mat(2, 3, CvType.CV_64F)
        val crop = Mat()
        try {
            affine.put(0, 0, *doubleArrayOf(
                transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
            ))
            Imgproc.warpAffine(
                frameBgr, crop, affine, Size(INPUT_SIZE.toDouble(), INPUT_SIZE.toDouble()),
                Imgproc.INTER_AREA, org.opencv.core.Core.BORDER_REPLICATE
            )
            val bytes = ByteArray(INPUT_SIZE * INPUT_SIZE * 3)
            val copied = crop.get(0, 0, bytes)
            require(copied == bytes.size) { "Không đọc đủ dữ liệu crop ArcFace." }

            val plane = INPUT_SIZE * INPUT_SIZE
            val tensor = FloatArray(plane * 3)
            for (pixel in 0 until plane) {
                val offset = pixel * 3
                val blue = bytes[offset].toInt() and 0xff
                val green = bytes[offset + 1].toInt() and 0xff
                val red = bytes[offset + 2].toInt() and 0xff
                // FaceFusion: BGR crop -> /127.5 - 1 -> RGB -> CHW.
                tensor[pixel] = red / 127.5f - 1f
                tensor[plane + pixel] = green / 127.5f - 1f
                tensor[plane * 2 + pixel] = blue / 127.5f - 1f
            }
            return PreparedInput(FloatBuffer.wrap(tensor), bytes)
        } finally {
            crop.release()
            affine.release()
        }
    }

    fun normalizeEmbedding(raw: FloatArray): FloatArray {
        require(raw.size == EMBEDDING_SIZE) { "ArcFace phải trả embedding 512 chiều." }
        require(raw.all { it.isFinite() }) { "Embedding ArcFace chứa giá trị không hữu hạn." }
        var squaredNorm = 0.0
        raw.forEach { squaredNorm += it.toDouble() * it.toDouble() }
        require(squaredNorm > 1e-20 && squaredNorm.isFinite()) {
            "Embedding ArcFace có norm bằng 0 hoặc không hợp lệ."
        }
        val norm = kotlin.math.sqrt(squaredNorm).toFloat()
        return FloatArray(raw.size) { raw[it] / norm }
    }
}
