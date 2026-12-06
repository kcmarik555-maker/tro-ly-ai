package vn.trolyai.app

import kotlin.math.floor

/**
 * Projects FaceOcc's visible-face mask into AlphaFace crop coordinates.
 *
 * FaceOcc and AlphaFace use different crop transforms. The FaceOcc transform
 * maps frame -> FaceOcc crop; the AlphaFace transform maps frame -> AlphaFace
 * crop. For every output AlphaFace pixel, this class inverse-maps to the frame
 * and then into the FaceOcc crop. Nearest-neighbour sampling preserves the
 * categorical segmentation boundary and zero-fills out-of-bounds pixels.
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
        require(sourceWidth > 0 && sourceHeight > 0 && targetSize > 0)
        require(faceOccMask.size == Math.multiplyExact(sourceWidth, sourceHeight)) {
            "Kích thước mặt nạ FaceOcc không khớp."
        }
        val f = frameToFaceOcc
        val a = frameToAlphaFace
        val faceOccValues = doubleArrayOf(f.m00, f.m01, f.m02, f.m10, f.m11, f.m12)
        val alphaValues = doubleArrayOf(
            a.m00.toDouble(), a.m01.toDouble(), a.m02.toDouble(),
            a.m10.toDouble(), a.m11.toDouble(), a.m12.toDouble()
        )
        require(faceOccValues.all { it.isFinite() } && alphaValues.all { it.isFinite() }) {
            "Ma trận chiếu mặt nạ chứa giá trị không hữu hạn."
        }

        // Invert frame -> AlphaFace crop. Unlike the POS-only FaceOcc matrix,
        // AlphaFace alignment may contain rotation and must not be simplified.
        val determinant = a.m00.toDouble() * a.m11 -
            a.m01.toDouble() * a.m10
        require(determinant.isFinite() && kotlin.math.abs(determinant) > 1e-10) {
            "Ma trận AlphaFace suy biến; không thể chiếu mặt nạ."
        }
        val output = ByteArray(Math.multiplyExact(targetSize, targetSize))
        for (y in 0 until targetSize) {
            for (x in 0 until targetSize) {
                val alphaX = x.toDouble() - a.m02
                val alphaY = y.toDouble() - a.m12
                val frameX = (a.m11 * alphaX - a.m01 * alphaY) / determinant
                val frameY = (-a.m10 * alphaX + a.m00 * alphaY) / determinant
                val faceX = f.m00 * frameX + f.m01 * frameY + f.m02
                val faceY = f.m10 * frameX + f.m11 * frameY + f.m12
                if (!faceX.isFinite() || !faceY.isFinite()) continue
                val sourceX = floor(faceX + 0.5).toInt()
                val sourceY = floor(faceY + 0.5).toInt()
                if (sourceX !in 0 until sourceWidth || sourceY !in 0 until sourceHeight) continue
                output[y * targetSize + x] = faceOccMask[sourceY * sourceWidth + sourceX]
            }
        }
        return output
    }
}
