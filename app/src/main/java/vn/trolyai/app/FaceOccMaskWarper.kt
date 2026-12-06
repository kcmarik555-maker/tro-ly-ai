package vn.trolyai.app

import kotlin.math.floor

/**
 * Experimental nearest-neighbour warp for FaceOcc's single-channel
 * segmentation mask. Coordinates are inverse-mapped like Pillow's
 * Image.Transform.AFFINE path; samples outside the source are zero-filled.
 *
 * This deliberately does not use the image crop warper's bilinear sampling:
 * upstream FaceOcc uses Pillow NEAREST for the segmentation mask.
 */
internal object FaceOccMaskWarper {
    fun warpNearest(
        sourceWidth: Int,
        sourceHeight: Int,
        sourceMask: ByteArray,
        sourceToCrop: FaceOccAlignment.Matrix2x3,
        targetSize: Int = FaceOccPreprocessor.INPUT_SIZE
    ): ByteArray {
        require(sourceWidth > 0 && sourceHeight > 0 && targetSize > 0)
        require(sourceMask.size == Math.multiplyExact(sourceWidth, sourceHeight)) {
            "Bộ đệm mask nguồn không khớp kích thước."
        }
        val m = sourceToCrop
        require(
            m.m00.isFinite() && m.m11.isFinite() &&
                m.m01.isFinite() && m.m10.isFinite() &&
                m.m02.isFinite() && m.m12.isFinite() &&
                m.m00 > 0.0 && m.m11 > 0.0 &&
                kotlin.math.abs(m.m01) < 1e-9 &&
                kotlin.math.abs(m.m10) < 1e-9 &&
                kotlin.math.abs(m.m00 - m.m11) < 1e-9
        ) { "FaceOcc mask chỉ chấp nhận ma trận POS đồng dạng." }

        val output = ByteArray(Math.multiplyExact(targetSize, targetSize))
        val scale = m.m00
        for (y in 0 until targetSize) {
            val sourceY = floor((y - m.m12) / scale + 0.5).toInt()
            if (sourceY !in 0 until sourceHeight) continue
            for (x in 0 until targetSize) {
                val sourceX = floor((x - m.m02) / scale + 0.5).toInt()
                if (sourceX !in 0 until sourceWidth) continue
                output[y * targetSize + x] = sourceMask[sourceY * sourceWidth + sourceX]
            }
        }
        return output
    }
}
