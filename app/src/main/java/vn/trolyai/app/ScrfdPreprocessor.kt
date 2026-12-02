package vn.trolyai.app

import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.min

/**
 * FaceFusion-compatible SCRFD input preparation.
 *
 * FaceFusion reads OpenCV BGR frames, restricts (never upscales) them to the
 * detector canvas, pads only on the right/bottom with raw zero pixels, then
 * converts HWC BGR to NCHW and applies (pixel - 127.5) / 128.
 */
internal object ScrfdPreprocessor {
    data class PreparedInput(
        val nchw: FloatBuffer,
        val canvasWidth: Int,
        val canvasHeight: Int,
        val resizedWidth: Int,
        val resizedHeight: Int,
        val originalWidth: Int,
        val originalHeight: Int
    )

    data class ResizeSize(val width: Int, val height: Int)

    /** Equivalent to FaceFusion restrict_frame: preserve aspect ratio, never upscale. */
    fun restrictedSize(
        sourceWidth: Int,
        sourceHeight: Int,
        canvasWidth: Int,
        canvasHeight: Int
    ): ResizeSize {
        require(sourceWidth > 0 && sourceHeight > 0 &&
            canvasWidth > 0 && canvasHeight > 0) { "Kích thước ảnh không hợp lệ." }
        val scale = min(
            1.0,
            min(canvasWidth.toDouble() / sourceWidth, canvasHeight.toDouble() / sourceHeight)
        )
        return ResizeSize(
            (sourceWidth * scale).toInt().coerceAtLeast(1),
            (sourceHeight * scale).toInt().coerceAtLeast(1)
        )
    }

    /**
     * Creates one [1,3,H,W] FLOAT input. Bitmap pixels are read as RGB by Android
     * and reordered to BGR to match FaceFusion's OpenCV image path.
     */
    fun prepare(
        source: Bitmap,
        canvasWidth: Int = 640,
        canvasHeight: Int = 640
    ): PreparedInput {
        require(canvasWidth > 0 && canvasHeight > 0 &&
            canvasWidth % 32 == 0 && canvasHeight % 32 == 0) {
            "SCRFD canvas phải dương và chia hết cho 32."
        }
        val originalWidth = source.width
        val originalHeight = source.height
        require(originalWidth > 0 && originalHeight > 0) { "Ảnh nguồn rỗng." }

        val size = restrictedSize(originalWidth, originalHeight, canvasWidth, canvasHeight)
        val scaled = if (size.width != originalWidth || size.height != originalHeight) {
            Bitmap.createScaledBitmap(source, size.width, size.height, true)
        } else source

        val planeSize = Math.multiplyExact(canvasWidth, canvasHeight)
        val totalSize = Math.multiplyExact(planeSize, 3)
        val pixels = IntArray(Math.multiplyExact(size.width, size.height))
        val data = FloatArray(totalSize)
        try {
            scaled.getPixels(pixels, 0, size.width, 0, 0, size.width, size.height)
            // FaceFusion pads raw BGR with zeros before normalization.
            for (i in 0 until planeSize) {
                data[i] = (0f - 127.5f) / 128f
                data[planeSize + i] = (0f - 127.5f) / 128f
                data[planeSize * 2 + i] = (0f - 127.5f) / 128f
            }
            for (y in 0 until size.height) {
                for (x in 0 until size.width) {
                    val argb = pixels[y * size.width + x]
                    val offset = y * canvasWidth + x
                    val red = ((argb ushr 16) and 0xff).toFloat()
                    val green = ((argb ushr 8) and 0xff).toFloat()
                    val blue = (argb and 0xff).toFloat()
                    data[offset] = (blue - 127.5f) / 128f
                    data[planeSize + offset] = (green - 127.5f) / 128f
                    data[planeSize * 2 + offset] = (red - 127.5f) / 128f
                }
            }
        } finally {
            if (scaled !== source) scaled.recycle()
        }
        return PreparedInput(
            nchw = FloatBuffer.wrap(data),
            canvasWidth = canvasWidth,
            canvasHeight = canvasHeight,
            resizedWidth = size.width,
            resizedHeight = size.height,
            originalWidth = originalWidth,
            originalHeight = originalHeight
        )
    }
}
