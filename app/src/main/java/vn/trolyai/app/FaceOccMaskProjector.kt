package vn.trolyai.app

import kotlin.math.floor

/**
 * Projects FaceOcc outputs into AlphaFace crop coordinates.
 *
 * FaceOcc and AlphaFace have independent frame-to-crop transforms. Each output
 * AlphaFace pixel is inverse-mapped to the frame, then mapped into FaceOcc.
 * Nearest-neighbour sampling preserves categorical boundaries and logit values.
 */
internal object FaceOccMaskProjector {
    fun projectToAlphaCrop(
        sourceWidth: Int,
        sourceHeight: Int,
        faceOccMask: ByteArray,
        frameToFaceOcc: FaceOccAlignment.Matrix2x3,
        frameToAlphaFace: FaceAlignment.Matrix2x3,
        targetSize: Int = FaceOccPreprocessor.INPUT_SIZE
    ): ByteArray {
        require(faceOccMask.size == Math.multiplyExact(sourceWidth, sourceHeight)) {
            "Kích thước mặt nạ FaceOcc không khớp."
        }
        val sampled = project(sourceWidth, sourceHeight, frameToFaceOcc, frameToAlphaFace, targetSize) {
            (faceOccMask[it].toInt() and 0xff).toDouble()
        }
        return ByteArray(sampled.size) { sampled[it].toInt().coerceIn(0, 255).toByte() }
    }

    fun projectLogitsToAlphaCrop(
        sourceWidth: Int,
        sourceHeight: Int,
        faceOccLogits: FloatArray,
        frameToFaceOcc: FaceOccAlignment.Matrix2x3,
        frameToAlphaFace: FaceAlignment.Matrix2x3,
        targetSize: Int = FaceOccPreprocessor.INPUT_SIZE
    ): FloatArray {
        require(faceOccLogits.size == Math.multiplyExact(sourceWidth, sourceHeight)) {
            "Kích thước logits FaceOcc không khớp."
        }
        require(faceOccLogits.all { it.isFinite() }) {
            "FaceOcc logits chứa giá trị không hữu hạn."
        }
        return project(sourceWidth, sourceHeight, frameToFaceOcc, frameToAlphaFace, targetSize) {
            faceOccLogits[it].toDouble()
        }.map { it.toFloat() }.toFloatArray()
    }

    private inline fun project(
        sourceWidth: Int,
        sourceHeight: Int,
        frameToFaceOcc: FaceOccAlignment.Matrix2x3,
        frameToAlphaFace: FaceAlignment.Matrix2x3,
        targetSize: Int,
        sample: (Int) -> Double
    ): DoubleArray {
        require(sourceWidth > 0 && sourceHeight > 0 && targetSize > 0)
        require(targetSize.toLong() * targetSize <= 16_777_216L)
        val f = frameToFaceOcc
        val a = frameToAlphaFace
        val values = doubleArrayOf(
            f.m00, f.m01, f.m02, f.m10, f.m11, f.m12,
            a.m00.toDouble(), a.m01.toDouble(), a.m02.toDouble(),
            a.m10.toDouble(), a.m11.toDouble(), a.m12.toDouble()
        )
        require(values.all { it.isFinite() }) { "Ma trận chiếu mặt nạ không hữu hạn." }
        val determinant = a.m00.toDouble() * a.m11 - a.m01.toDouble() * a.m10
        require(determinant.isFinite() && kotlin.math.abs(determinant) > 1e-10) {
            "Ma trận AlphaFace suy biến; không thể chiếu mặt nạ."
        }
        val output = DoubleArray(Math.multiplyExact(targetSize, targetSize))
        for (y in 0 until targetSize) for (x in 0 until targetSize) {
            val alphaX = x.toDouble() - a.m02
            val alphaY = y.toDouble() - a.m12
            val frameX = (a.m11 * alphaX - a.m01 * alphaY) / determinant
            val frameY = (-a.m10 * alphaX + a.m00 * alphaY) / determinant
            val faceX = f.m00 * frameX + f.m01 * frameY + f.m02
            val faceY = f.m10 * frameX + f.m11 * frameY + f.m12
            if (!faceX.isFinite() || !faceY.isFinite()) continue
            val sx = floor(faceX + 0.5).toInt()
            val sy = floor(faceY + 0.5).toInt()
            if (sx !in 0 until sourceWidth || sy !in 0 until sourceHeight) continue
            output[y * targetSize + x] = sample(sy * sourceWidth + sx)
        }
        return output
    }
}
