package vn.trolyai.app

import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.min
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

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
     * Direct BGR-Mat path for video frames. Avoids the costly BGR -> Bitmap ->
     * pixel-array round trip on every decoded frame.
     */
    fun prepare(
        source: Mat,
        canvasWidth: Int = 640,
        canvasHeight: Int = 640
    ): PreparedInput {
        require(canvasWidth > 0 && canvasHeight > 0 &&
            canvasWidth % 32 == 0 && canvasHeight % 32 == 0) {
            "SCRFD canvas phải dương và chia hết cho 32."
        }
        require(!source.empty() && source.channels() == 3 && source.depth() == CvType.CV_8U) {
            "SCRFD cần khung hình BGR 8-bit có ba kênh."
        }
        val originalWidth = source.cols()
        val originalHeight = source.rows()
        val size = restrictedSize(originalWidth, originalHeight, canvasWidth, canvasHeight)
        val resized = Mat()
        try {
            if (size.width == originalWidth && size.height == originalHeight) {
                source.copyTo(resized)
            } else {
                Imgproc.resize(source, resized, Size(size.width.toDouble(), size.height.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            }
            val pixelCount = Math.multiplyExact(size.width, size.height)
            val bytes = ByteArray(Math.multiplyExact(pixelCount, 3))
            val copied = resized.get(0, 0, bytes)
            require(copied == bytes.size) { "Không đọc đủ dữ liệu BGR cho SCRFD." }
            return packBgr(bytes, size, originalWidth, originalHeight, canvasWidth, canvasHeight)
        } finally {
            resized.release()
        }
    }

    private fun packBgr(
        pixels: ByteArray,
        size: ResizeSize,
        originalWidth: Int,
        originalHeight: Int,
        canvasWidth: Int,
        canvasHeight: Int
    ): PreparedInput {
        val planeSize = Math.multiplyExact(canvasWidth, canvasHeight)
        val data = FloatArray(Math.multiplyExact(planeSize, 3))
        val pad = (0f - 127.5f) / 128f
        data.fill(pad)
        for (y in 0 until size.height) {
            for (x in 0 until size.width) {
                val sourceOffset = (y * size.width + x) * 3
                val targetOffset = y * canvasWidth + x
                data[targetOffset] = ((pixels[sourceOffset].toInt() and 0xff) - 127.5f) / 128f
                data[planeSize + targetOffset] = ((pixels[sourceOffset + 1].toInt() and 0xff) - 127.5f) / 128f
                data[planeSize * 2 + targetOffset] = ((pixels[sourceOffset + 2].toInt() and 0xff) - 127.5f) / 128f
            }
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
