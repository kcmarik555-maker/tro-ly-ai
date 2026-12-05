package vn.trolyai.app

import android.media.MediaFormat

/**
 * Explicit Y'CbCr metadata reported by the source track or decoder.
 *
 * This type deliberately does not guess HDR transfer behavior. A missing
 * standard/range remains unknown so callers can apply a documented fallback.
 */
internal data class FaceSwapColorProfile(
    val matrix: Matrix,
    val range: Range,
    val transfer: Int?
) {
    enum class Matrix { BT601, BT709, BT2020_NCL }
    enum class Range { LIMITED, FULL }

    /** HDR transfer functions require tone mapping, which this SDR pipeline does not implement. */
    fun isHdrTransfer(): Boolean = transfer == MediaFormat.COLOR_TRANSFER_ST2084 ||
        transfer == MediaFormat.COLOR_TRANSFER_HLG

    data class Coefficients(
        val yOffset: Float,
        val yScale: Float,
        val redV: Float,
        val greenU: Float,
        val greenV: Float,
        val blueU: Float
    )

    fun coefficients(): Coefficients = when (range) {
        Range.LIMITED -> when (matrix) {
            Matrix.BT601 -> Coefficients(16f / 255f, 1.164383f, 1.596027f, -0.391762f, -0.812968f, 2.017232f)
            Matrix.BT709 -> Coefficients(16f / 255f, 1.164383f, 1.792741f, -0.213249f, -0.532909f, 2.112402f)
            Matrix.BT2020_NCL -> Coefficients(16f / 255f, 1.164383f, 1.678674f, -0.187326f, -0.650424f, 2.141772f)
        }
        Range.FULL -> when (matrix) {
            Matrix.BT601 -> Coefficients(0f, 1f, 1.402f, -0.344136f, -0.714136f, 1.772f)
            Matrix.BT709 -> Coefficients(0f, 1f, 1.5748f, -0.187324f, -0.468124f, 1.8556f)
            Matrix.BT2020_NCL -> Coefficients(0f, 1f, 1.4746f, -0.164553f, -0.571353f, 1.8814f)
        }
    }

    companion object {
        /** Returns null unless both matrix and range are explicitly identified. */
        fun fromFormat(format: MediaFormat): FaceSwapColorProfile? {
            val matrix = when (
                if (format.containsKey(MediaFormat.KEY_COLOR_STANDARD)) {
                    format.getInteger(MediaFormat.KEY_COLOR_STANDARD)
                } else null
            ) {
                MediaFormat.COLOR_STANDARD_BT709 -> Matrix.BT709
                MediaFormat.COLOR_STANDARD_BT601_PAL,
                MediaFormat.COLOR_STANDARD_BT601_NTSC -> Matrix.BT601
                MediaFormat.COLOR_STANDARD_BT2020 -> Matrix.BT2020_NCL
                else -> null
            } ?: return null

            val range = when (
                if (format.containsKey(MediaFormat.KEY_COLOR_RANGE)) {
                    format.getInteger(MediaFormat.KEY_COLOR_RANGE)
                } else null
            ) {
                MediaFormat.COLOR_RANGE_LIMITED -> Range.LIMITED
                MediaFormat.COLOR_RANGE_FULL -> Range.FULL
                else -> null
            } ?: return null

            val transfer = if (format.containsKey(MediaFormat.KEY_COLOR_TRANSFER)) {
                format.getInteger(MediaFormat.KEY_COLOR_TRANSFER)
            } else null
            return FaceSwapColorProfile(matrix, range, transfer)
        }
    }
}
