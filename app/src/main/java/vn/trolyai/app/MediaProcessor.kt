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

/** Converts selected media into bounded JPEG frames for vision inference. */
object MediaProcessor {
    private const val MAX_EDGE = 1280
    private const val JPEG_QUALITY = 78
    private const val MAX_IMAGE_BYTES = 2 * 1024 * 1024

    fun process(context: Context, uri: Uri, isVideo: Boolean): JSONArray {
        return if (isVideo) processVideo(context, uri)
        else JSONArray().put(processImage(context, uri, "Ảnh được đính kèm"))
    }

    private fun processImage(context: Context, uri: Uri, label: String): JSONObject {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, bounds)
        } ?: throw IllegalArgumentException("Không đọc được ảnh")
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Tệp ảnh không hợp lệ" }

        var sample = 1
        while (bounds.outWidth / sample > MAX_EDGE * 2 ||
            bounds.outHeight / sample > MAX_EDGE * 2) sample *= 2

        val options = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.RGB_565
        }
        val bitmap = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, options)
        } ?: throw IllegalArgumentException("Không giải mã được ảnh")

        try {
            val bytes = encodeBoundedJpeg(bitmap)
            return JSONObject()
                .put("mime", "image/jpeg")
                .put("data", Base64.encodeToString(bytes, Base64.NO_WRAP))
                .put("preview", previewBase64(bitmap))
                .put("kind", "image")
                .put("label", label)
        } finally {
            bitmap.recycle()
        }
    }

    /** Small JPEG thumbnail used only by the UI preview; never sent as model input. */
    private fun previewBase64(source: Bitmap): String {
        val edge = 240
        val scale = minOf(1f, edge.toFloat() / maxOf(source.width, source.height))
        val width = (source.width * scale).toInt().coerceAtLeast(1)
        val height = (source.height * scale).toInt().coerceAtLeast(1)
        val thumb = if (width != source.width || height != source.height)
            Bitmap.createScaledBitmap(source, width, height, true) else source
        try {
            val out = ByteArrayOutputStream()
            if (!thumb.compress(Bitmap.CompressFormat.JPEG, 48, out)) {
                throw IllegalArgumentException("Không tạo được ảnh xem trước")
            }
            return Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
        } finally {
            if (thumb !== source) thumb.recycle()
        }
    }

    /** Downscale and retry JPEG compression so video frames obey the native 2 MiB cap. */
    private fun encodeBoundedJpeg(source: Bitmap, preferredEdge: Int = MAX_EDGE): ByteArray {
        val edges = intArrayOf(preferredEdge, 720, 512)
        val qualities = intArrayOf(JPEG_QUALITY, 68, 58, 48)
        for (edge in edges) {
            val scale = minOf(1f, edge.toFloat() / maxOf(source.width, source.height))
            val width = (source.width * scale).toInt().coerceAtLeast(1)
            val height = (source.height * scale).toInt().coerceAtLeast(1)
            val scaled = if (width != source.width || height != source.height)
                Bitmap.createScaledBitmap(source, width, height, true) else source
            try {
                for (quality in qualities) {
                    val out = ByteArrayOutputStream()
                    if (!scaled.compress(Bitmap.CompressFormat.JPEG, quality, out)) {
                        throw IllegalArgumentException("Không mã hóa được khung hình JPEG")
                    }
                    val bytes = out.toByteArray()
                    if (bytes.size <= MAX_IMAGE_BYTES) return bytes
                }
            } finally {
                if (scaled !== source) scaled.recycle()
            }
        }
        throw IllegalArgumentException("Khung hình sau khi giảm độ phân giải và nén vẫn vượt 2 MB")
    }

    private fun processVideo(context: Context, uri: Uri): JSONArray {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val durationMs = retriever.extractMetadata(
                MediaMetadataRetriever.METADATA_KEY_DURATION
            )?.toLongOrNull() ?: 0L
            require(durationMs > 0L) { "Không đọc được thời lượng video" }
            require(durationMs <= 5 * 60 * 1000L) {
                "Video dài hơn 5 phút; hãy cắt ngắn trước khi phân tích"
            }

            // Adaptive timeline sampling: 6 frames for short clips, up to 12 for longer clips. These frames are model inputs, not only UI previews. Full frame-by-frame analysis requires a temporal vision pipeline.
            val count = (durationMs / 5_000L).toInt().coerceIn(6, 12)
            val frames = JSONArray()
            for (i in 0 until count) {
                val fraction = 0.02 + (0.96 * i / (count - 1))
                val timeMs = (durationMs * fraction).toLong()
                val frame = retriever.getFrameAtTime(
                    timeMs * 1000L,
                    MediaMetadataRetriever.OPTION_CLOSEST
                ) ?: continue
                try {
                    val bytes = encodeBoundedJpeg(frame, preferredEdge = 960)
                    frames.put(
                        JSONObject()
                            .put("mime", "image/jpeg")
                            .put("data", Base64.encodeToString(bytes, Base64.NO_WRAP))
                            .put("preview", previewBase64(frame))
                            .put("kind", "video_frame")
                            .put("label", "Khung hình tại ${timeMs / 1000}s")
                    )
                } finally {
                    frame.recycle()
                }
            }
            require(frames.length() > 0) { "Không trích xuất được khung hình video" }
            return frames
        } finally {
            retriever.release()
        }
    }
}
