package vn.trolyai.app

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Experimental FaceOcc image crop warper.
 *
 * Reproduces the upstream crop geometry, BORDER_REFLECT_101 sampling and
 * 10x10 blur of padded pixels. Bilinear interpolation is implemented in
 * Kotlin; pixel-level parity with OpenCV/Pillow must still be measured.
 *
 * Input/output pixels are interleaved BGR bytes. The transform maps source
 * pixel coordinates to output crop coordinates.
 */
internal object FaceOccCropWarper {
    private const val BLUR_SIZE = 10
    private const val BLUR_ANCHOR = 5

    fun warpBgr(
        sourceWidth: Int,
        sourceHeight: Int,
        sourceBgr: ByteArray,
        sourceToCrop: FaceOccAlignment.Matrix2x3,
        targetSize: Int = FaceOccPreprocessor.INPUT_SIZE
    ): ByteArray {
        require(sourceWidth > 1 && sourceHeight > 1 && targetSize > 0)
        require(sourceBgr.size == Math.multiplyExact(
            Math.multiplyExact(sourceWidth, sourceHeight), 3
        )) { "Bộ đệm BGR nguồn không khớp kích thước ảnh." }
        val m = sourceToCrop
        require(
            m.m00.isFinite() && m.m11.isFinite() &&
                m.m01.isFinite() && m.m10.isFinite() &&
                m.m02.isFinite() && m.m12.isFinite() &&
                m.m00 > 0.0 && m.m11 > 0.0 &&
                kotlin.math.abs(m.m01) < 1e-9 &&
                kotlin.math.abs(m.m10) < 1e-9 &&
                kotlin.math.abs(m.m00 - m.m11) < 1e-9
        ) { "FaceOcc chỉ chấp nhận ma trận POS đồng dạng, không xoay." }

        val targetPixels = Math.multiplyExact(targetSize, targetSize)
        val targetBytes = Math.multiplyExact(targetPixels, 3)
        val warped = ByteArray(targetBytes)
        val scale = m.m00
        for (y in 0 until targetSize) {
            val sourceY = (y - m.m12) / scale
            for (x in 0 until targetSize) {
                val sourceX = (x - m.m02) / scale
                val out = (y * targetSize + x) * 3
                sampleBilinearReflect101(
                    sourceBgr, sourceWidth, sourceHeight, sourceX, sourceY, warped, out
                )
            }
        }

        // Match FaceOcc's upstream two-corner padding-region convention.
        val corner0X = (m.m02).toInt()
        val corner0Y = (m.m12).toInt()
        val corner1X = (m.m00 * (sourceWidth - 1) + m.m02).toInt()
        val corner1Y = (m.m11 * (sourceHeight - 1) + m.m12).toInt()
        val padLeft = max(corner0X, 0)
        val padTop = max(corner0Y, 0)
        val padRight = min(corner1X, targetSize - 1)
        val padBottom = min(corner1Y, targetSize - 1)

        val output = warped.copyOf()
        val blurred = ByteArray(3)
        for (y in 0 until targetSize) {
            for (x in 0 until targetSize) {
                val padded = y < padTop || y >= padBottom ||
                    x < padLeft || x >= padRight
                if (!padded) continue
                boxBlurPixel(warped, targetSize, x, y, blurred)
                val offset = (y * targetSize + x) * 3
                for (channel in 0..2) output[offset + channel] = blurred[channel]
            }
        }
        return output
    }

    private fun sampleBilinearReflect101(
        source: ByteArray,
        width: Int,
        height: Int,
        x: Double,
        y: Double,
        output: ByteArray,
        outputOffset: Int
    ) {
        val x0 = floor(x).toInt()
        val y0 = floor(y).toInt()
        val fx = x - x0
        val fy = y - y0
        val x1 = x0 + 1
        val y1 = y0 + 1
        for (channel in 0..2) {
            val p00 = unsigned(source[(reflect101(y0, height) * width + reflect101(x0, width)) * 3 + channel])
            val p10 = unsigned(source[(reflect101(y0, height) * width + reflect101(x1, width)) * 3 + channel])
            val p01 = unsigned(source[(reflect101(y1, height) * width + reflect101(x0, width)) * 3 + channel])
            val p11 = unsigned(source[(reflect101(y1, height) * width + reflect101(x1, width)) * 3 + channel])
            val top = p00 * (1.0 - fx) + p10 * fx
            val bottom = p01 * (1.0 - fx) + p11 * fx
            output[outputOffset + channel] =
                (top * (1.0 - fy) + bottom * fy).toInt().coerceIn(0, 255).toByte()
        }
    }

    private fun boxBlurPixel(
        image: ByteArray,
        size: Int,
        x: Int,
        y: Int,
        result: ByteArray
    ) {
        var sumB = 0
        var sumG = 0
        var sumR = 0
        for (dy in -BLUR_ANCHOR until BLUR_SIZE - BLUR_ANCHOR) {
            val sy = reflect101(y + dy, size)
            for (dx in -BLUR_ANCHOR until BLUR_SIZE - BLUR_ANCHOR) {
                val sx = reflect101(x + dx, size)
                val offset = (sy * size + sx) * 3
                sumB += unsigned(image[offset])
                sumG += unsigned(image[offset + 1])
                sumR += unsigned(image[offset + 2])
            }
        }
        val divisor = (BLUR_SIZE * BLUR_SIZE).toDouble()
        result[0] = kotlin.math.round(sumB / divisor).toInt().toByte()
        result[1] = kotlin.math.round(sumG / divisor).toInt().toByte()
        result[2] = kotlin.math.round(sumR / divisor).toInt().toByte()
    }

    private fun reflect101(value: Int, length: Int): Int {
        if (length <= 1) return 0
        val period = 2 * length - 2
        val folded = ((value % period) + period) % period
        return if (folded < length) folded else period - folded
    }

    private fun unsigned(value: Byte): Int = value.toInt() and 0xff
}
