package vn.trolyai.app

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Experimental FaceOcc image crop warper.
 *
 * Reproduces FaceOcc's POS crop geometry, BORDER_REFLECT_101 sampling and
 * 10x10 blur of padded pixels. Bilinear sampling uses OpenCV's 5-bit
 * interpolation table and 15-bit coefficient accumulation rather than
 * unquantized floating-point interpolation.
 *
 * Input/output pixels are interleaved BGR bytes. The transform maps source
 * pixel coordinates to output crop coordinates.
 */
internal object FaceOccCropWarper {
    private const val BLUR_SIZE = 10
    private const val BLUR_ANCHOR = 5
    private const val INTER_BITS = 5
    private const val INTER_TAB_SIZE = 1 shl INTER_BITS
    private const val COEF_BITS = 15
    private const val COEF_SCALE = 1 shl COEF_BITS
    private const val COEF_ROUND = 1 shl (COEF_BITS - 1)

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
        val corner0X = m.m02.toInt()
        val corner0Y = m.m12.toInt()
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
        var x0 = floor(x).toInt()
        var y0 = floor(y).toInt()
        var fractionX = Math.rint((x - x0) * INTER_TAB_SIZE).toInt()
        var fractionY = Math.rint((y - y0) * INTER_TAB_SIZE).toInt()
        if (fractionX == INTER_TAB_SIZE) {
            x0++
            fractionX = 0
        }
        if (fractionY == INTER_TAB_SIZE) {
            y0++
            fractionY = 0
        }

        val fx = fractionX.toDouble() / INTER_TAB_SIZE
        val fy = fractionY.toDouble() / INTER_TAB_SIZE
        val c00 = Math.rint((1.0 - fx) * (1.0 - fy) * COEF_SCALE).toInt()
        val c10 = Math.rint(fx * (1.0 - fy) * COEF_SCALE).toInt()
        val c01 = Math.rint((1.0 - fx) * fy * COEF_SCALE).toInt()
        val c11 = COEF_SCALE - c00 - c10 - c01

        val topY = reflect101(y0, height)
        val bottomY = reflect101(y0 + 1, height)
        val leftX = reflect101(x0, width)
        val rightX = reflect101(x0 + 1, width)
        val topLeft = (topY * width + leftX) * 3
        val topRight = (topY * width + rightX) * 3
        val bottomLeft = (bottomY * width + leftX) * 3
        val bottomRight = (bottomY * width + rightX) * 3

        for (channel in 0..2) {
            val sum =
                unsigned(source[topLeft + channel]) * c00 +
                unsigned(source[topRight + channel]) * c10 +
                unsigned(source[bottomLeft + channel]) * c01 +
                unsigned(source[bottomRight + channel]) * c11
            output[outputOffset + channel] =
                ((sum + COEF_ROUND) shr COEF_BITS).coerceIn(0, 255).toByte()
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
        // OpenCV's saturate_cast rounds positive half values upward.
        result[0] = (sumB / divisor).roundToInt().toByte()
        result[1] = (sumG / divisor).roundToInt().toByte()
        result[2] = (sumR / divisor).roundToInt().toByte()
    }

    private fun reflect101(value: Int, length: Int): Int {
        if (length <= 1) return 0
        val period = 2 * length - 2
        val folded = ((value % period) + period) % period
        return if (folded < length) folded else period - folded
    }

    private fun unsigned(value: Byte): Int = value.toInt() and 0xff
}
