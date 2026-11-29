package vn.trolyai.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream

/** Converts selected media into bounded JPEG frames for OpenAI-compatible vision APIs. */
object MediaProcessor {
    private const val MAX_EDGE = 1280
    private const val JPEG_QUALITY = 78
    private const val MAX_IMAGE_BYTES = 2 * 1024 * 1024

    fun process(context: Context, uri: Uri, isVideo: Boolean): JSONArray {
        return if (isVideo) processVideo(context, uri) else JSONArray().put(processImage(context, uri, "Ảnh được đính kèm"))
    }

    private fun processImage(context: Context, uri: Uri, label: String): JSONObject {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            ?: throw IllegalArgumentException("Không đọc được ảnh")
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Tệp ảnh không hợp lệ" }
        var sample = 1
        while (bounds.outWidth / sample > MAX_EDGE * 2 || bounds.outHeight / sample > MAX_EDGE * 2) sample *= 2
        val options = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.RGB_565 }
        val bitmap = context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
            ?: throw IllegalArgumentException("Không giải mã được ảnh")
        try {
            val scale = minOf(1f, MAX_EDGE.toFloat() / maxOf(bitmap.width, bitmap.height))
            val width = (bitmap.width * scale).toInt().coerceAtLeast(1)
            val height = (bitmap.height * scale).toInt().coerceAtLeast(1)
            val resized = if (width != bitmap.width || height != bitmap.height) Bitmap.createScaledBitmap(bitmap, width, height, true) else bitmap
            try {
                var quality = JPEG_QUALITY
                var bytes: ByteArray
                do {
                    val out = ByteArrayOutputStream()
                    resized.compress(Bitmap.CompressFormat.JPEG, quality, out)
                    bytes = out.toByteArray()
                    quality -= 10
                } while (bytes.size > MAX_IMAGE_BYTES && quality >= 48)
                require(bytes.size <= MAX_IMAGE_BYTES) { "Ảnh sau nén vẫn quá lớn" }
                return JSONObject().put("mime", "image/jpeg").put("data", Base64.encodeToString(bytes, Base64.NO_WRAP)).put("label", label)
            } finally { if (resized !== bitmap) resized.recycle() }
        } finally { bitmap.recycle() }
    }

    private fun processVideo(context: Context, uri: Uri): JSONArray {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            require(durationMs > 0L) { "Không đọc được thời lượng video" }
            require(durationMs <= 5 * 60 * 1000L) { "Video dài hơn 5 phút; hãy cắt ngắn trước khi phân tích" }
            val count = if (durationMs < 8000L) 3 else 4
            val frames = JSONArray()
            for (i in 0 until count) {
                val timeMs = if (count == 1) 0L else durationMs * i / (count - 1)
                val frame = retriever.getFrameAtTime(timeMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    ?: continue
                try {
                    val out = ByteArrayOutputStream()
                    val scale = minOf(1f, MAX_EDGE.toFloat() / maxOf(frame.width, frame.height))
                    val w = (frame.width * scale).toInt().coerceAtLeast(1)
                    val h = (frame.height * scale).toInt().coerceAtLeast(1)
                    val scaled = if (w != frame.width || h != frame.height) Bitmap.createScaledBitmap(frame, w, h, true) else frame
                    try { scaled.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out) } finally { if (scaled !== frame) scaled.recycle() }
                    val bytes = out.toByteArray()
                    require(bytes.size <= MAX_IMAGE_BYTES) { "Khung hình video quá lớn sau nén" }
                    frames.put(JSONObject().put("mime", "image/jpeg").put("data", Base64.encodeToString(bytes, Base64.NO_WRAP)).put("label", "Khung hình tại ${timeMs / 1000}s"))
                } finally { frame.recycle() }
            }
            require(frames.length() > 0) { "Không trích xuất được khung hình video" }
            return frames
        } finally { retriever.release() }
    }
}