package vn.trolyai.app

import android.graphics.ImageFormat
import android.graphics.Rect
import android.media.Image
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.IOException

/**
 * Converts one decoder-owned YUV_420_888 Image to an owned BGR Mat.
 *
 * Handles independent row/pixel strides for all three planes and respects the
 * crop rectangle. The returned Mat is owned by the caller and must be released.
 * The Image remains owned by the decoder and must stay open until conversion
 * returns; no plane buffer is retained.
 */
internal object FaceSwapYuv420Converter {
    private const val MAX_PIXELS = 8_000_000L
    private const val MAX_SIDE = 3840

    @Throws(IOException::class)
    fun toBgr(image: Image, colorProfile: FaceSwapColorProfile? = null): Mat {
        if (image.format != ImageFormat.YUV_420_888) {
            throw IOException("Decoder phải cung cấp ảnh YUV_420_888.")
        }
        if (image.planes.size != 3) {
            throw IOException("Ảnh YUV không có đủ ba plane.")
        }
        val crop = Rect(image.cropRect)
        if (crop.isEmpty || crop.left < 0 || crop.top < 0 ||
            crop.right > image.width || crop.bottom > image.height ||
            crop.left % 2 != 0 || crop.top % 2 != 0 ||
            crop.width() % 2 != 0 || crop.height() % 2 != 0
        ) {
            throw IOException("Vùng crop YUV 4:2:0 phải hợp lệ và có tọa độ/kích thước chẵn.")
        }
        val width = crop.width()
        val height = crop.height()
        if (width !in 2..MAX_SIDE || height !in 2..MAX_SIDE ||
            width.toLong() * height.toLong() > MAX_PIXELS
        ) {
            throw IOException("Khung hình vượt giới hạn chuyển đổi YUV (tối đa 8 MP).")
        }

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        validatePlane(yPlane, "Y")
        validatePlane(uPlane, "U")
        validatePlane(vPlane, "V")

        val frameBytes = try {
            Math.multiplyExact(width, height)
        } catch (_: ArithmeticException) {
            throw IOException("Kích thước khung hình YUV vượt giới hạn.")
        }
        val nv21 = ByteArray(frameBytes + frameBytes / 2)
        copyPlane(
            yPlane, crop.left, crop.top, width, height,
            nv21, 0, width, "Y"
        )
        val chromaWidth = width / 2
        val chromaHeight = height / 2
        val chromaOffset = frameBytes
        // NV21 stores interleaved VU pairs. Copy using each source plane's own
        // pixelStride instead of assuming the U/V buffers are tightly packed.
        val uBuffer = uPlane.buffer.duplicate()
        val vBuffer = vPlane.buffer.duplicate()
        val uBase = uBuffer.position().toLong()
        val vBase = vBuffer.position().toLong()
        val uLimit = uBuffer.limit().toLong()
        val vLimit = vBuffer.limit().toLong()
        val chromaLeft = crop.left / 2
        val chromaTop = crop.top / 2
        var out = chromaOffset
        for (row in 0 until chromaHeight) {
            val uRow = uBase + (chromaTop.toLong() + row) * uPlane.rowStride.toLong() +
                chromaLeft.toLong() * uPlane.pixelStride.toLong()
            val vRow = vBase + (chromaTop.toLong() + row) * vPlane.rowStride.toLong() +
                chromaLeft.toLong() * vPlane.pixelStride.toLong()
            for (column in 0 until chromaWidth) {
                val uIndex = uRow + column.toLong() * uPlane.pixelStride.toLong()
                val vIndex = vRow + column.toLong() * vPlane.pixelStride.toLong()
                if (uIndex < uBase || uIndex >= uLimit || vIndex < vBase || vIndex >= vLimit) {
                    throw IOException("Plane chroma YUV bị thiếu dữ liệu hoặc stride không hợp lệ.")
                }
                nv21[out++] = vBuffer.get(vIndex.toInt())
                nv21[out++] = uBuffer.get(uIndex.toInt())
            }
        }

        val packed = Mat(height + height / 2, width, CvType.CV_8UC1)
        val bgr = Mat()
        try {
            val copied = packed.put(0, 0, nv21)
            if (copied != nv21.size) {
                throw IOException("Không sao chép đủ dữ liệu YUV vào bộ đệm OpenCV.")
            }
            if (colorProfile == null ||
                (colorProfile.matrix == FaceSwapColorProfile.Matrix.BT601 &&
                    colorProfile.range == FaceSwapColorProfile.Range.LIMITED)
            ) {
                // Preserve OpenCV's optimized path for the common BT.601 limited case.
                Imgproc.cvtColor(packed, bgr, Imgproc.COLOR_YUV2BGR_NV21)
            } else {
                convertWithProfile(nv21, width, height, colorProfile, bgr)
            }
            if (bgr.empty() || bgr.cols() != width || bgr.rows() != height || bgr.channels() != 3) {
                throw IOException("Không chuyển được khung hình YUV sang BGR.")
            }
            return bgr
        } catch (failure: Exception) {
            bgr.release()
            if (failure is IOException) throw failure
            throw IOException("Chuyển YUV_420_888 sang BGR thất bại.", failure)
        } finally {
            packed.release()
            nv21.fill(0)
        }
    }


    /**
     * Coefficient-aware conversion for explicitly tagged non-default Y'CbCr.
     *
     * Chroma is shared by each 2x2 luma block in 4:2:0. Precompute the
     * 8-bit luma/chroma contribution tables and apply each chroma sample to
     * its four pixels, avoiding repeated divisions and matrix multiplications
     * for every output pixel on the CPU fallback path.
     */
    private fun convertWithProfile(
        nv21: ByteArray,
        width: Int,
        height: Int,
        profile: FaceSwapColorProfile,
        destination: Mat
    ) {
        val output = convertNv21ToBgrBytes(nv21, width, height, profile)
        try {
            destination.create(height, width, CvType.CV_8UC3)
            val copied = destination.put(0, 0, output)
            if (copied != output.size) throw IOException("Không ghi đủ dữ liệu BGR theo chuẩn màu nguồn.")
        } finally {
            output.fill(0)
        }
    }

    /**
     * Pure NV21-to-BGR conversion for explicit non-default color profiles.
     * Kept independent of OpenCV so exact pixel values can be unit-tested.
     */
    internal fun convertNv21ToBgrBytes(
        nv21: ByteArray,
        width: Int,
        height: Int,
        profile: FaceSwapColorProfile
    ): ByteArray {
        require(width >= 2 && height >= 2 && width % 2 == 0 && height % 2 == 0) {
            "NV21 dimensions must be positive and even"
        }
        val ySize = Math.multiplyExact(width, height)
        require(nv21.size == ySize + ySize / 2) { "Invalid NV21 buffer size" }
        val coefficients = profile.coefficients()
        val yLookup = FloatArray(256)
        val redFromV = FloatArray(256)
        val greenFromV = FloatArray(256)
        val greenFromU = FloatArray(256)
        val blueFromU = FloatArray(256)
        for (code in 0..255) {
            val normalized = code / 255f
            yLookup[code] = (normalized - coefficients.yOffset) * coefficients.yScale
            // 8-bit digital Y'CbCr neutral chroma is code 128, not 127.5.\n            val chroma = (code - 128) / 255f
            redFromV[code] = coefficients.redV * chroma
            greenFromV[code] = coefficients.greenV * chroma
            greenFromU[code] = coefficients.greenU * chroma
            blueFromU[code] = coefficients.blueU * chroma
        }

        val output = ByteArray(ySize * 3)
        val chromaHeight = height / 2
        val chromaWidth = width / 2
        for (chromaY in 0 until chromaHeight) {
            val topLumaRow = chromaY * 2 * width
            val bottomLumaRow = topLumaRow + width
            val chromaRow = ySize + chromaY * width
            for (chromaX in 0 until chromaWidth) {
                val leftX = chromaX * 2
                val chromaIndex = chromaRow + chromaX * 2
                val vCode = nv21[chromaIndex].toInt() and 0xff
                val uCode = nv21[chromaIndex + 1].toInt() and 0xff
                val rV = redFromV[vCode]
                val gUV = greenFromV[vCode] + greenFromU[uCode]
                val bU = blueFromU[uCode]
                writePixel(output, nv21, yLookup, topLumaRow + leftX, bU, gUV, rV)
                writePixel(output, nv21, yLookup, topLumaRow + leftX + 1, bU, gUV, rV)
                writePixel(output, nv21, yLookup, bottomLumaRow + leftX, bU, gUV, rV)
                writePixel(output, nv21, yLookup, bottomLumaRow + leftX + 1, bU, gUV, rV)
            }
        }
        return output
    }

    private fun writePixel(
        output: ByteArray,
        nv21: ByteArray,
        yLookup: FloatArray,
        pixel: Int,
        blueContribution: Float,
        greenContribution: Float,
        redContribution: Float
    ) {
        val y = yLookup[nv21[pixel].toInt() and 0xff]
        val out = pixel * 3
        output[out] = toByte(y + blueContribution)
        output[out + 1] = toByte(y + greenContribution)
        output[out + 2] = toByte(y + redContribution)
    }

    private fun toByte(value: Float): Byte =
        (value.coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()

    private fun validatePlane(plane: Image.Plane, label: String) {
        if (plane.rowStride <= 0 || plane.pixelStride <= 0 || !plane.buffer.hasRemaining()) {
            throw IOException("Plane $label có stride hoặc vùng dữ liệu không hợp lệ.")
        }
    }

    private fun copyPlane(
        plane: Image.Plane,
        startX: Int,
        startY: Int,
        width: Int,
        height: Int,
        destination: ByteArray,
        destinationOffset: Int,
        destinationRowStride: Int,
        label: String
    ) {
        val source = plane.buffer.duplicate()
        val base = source.position().toLong()
        val limit = source.limit().toLong()
        for (row in 0 until height) {
            val rowStart = base + (startY.toLong() + row) * plane.rowStride.toLong() +
                startX.toLong() * plane.pixelStride.toLong()
            val destinationRow = destinationOffset + row * destinationRowStride
            for (column in 0 until width) {
                val sourceIndex = rowStart + column.toLong() * plane.pixelStride.toLong()
                if (sourceIndex < base || sourceIndex >= limit) {
                    throw IOException("Plane $label bị thiếu dữ liệu hoặc stride không hợp lệ.")
                }
                destination[destinationRow + column] = source.get(sourceIndex.toInt())
            }
        }
    }
}
