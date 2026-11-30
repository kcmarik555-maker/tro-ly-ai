package vn.trolyai.app

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

/** Lightweight offline collage renderer. It decodes bounded previews and never changes originals. */
object ImageStudio {
    data class Result(val uri: Uri, val width: Int, val height: Int, val imageCount: Int)

    fun createCollage(context: Context, sources: List<Uri>, columns: Int = 2): Result {
        require(sources.size in 2..9) { "Chọn từ 2 đến 9 ảnh để ghép." }
        require(columns in 2..3) { "Bố cục chỉ hỗ trợ 2 hoặc 3 cột." }

        val cell = 600
        val gap = 12
        val actualColumns = min(columns, sources.size)
        val rows = (sources.size + actualColumns - 1) / actualColumns
        val width = actualColumns * cell + (actualColumns + 1) * gap
        val height = rows * cell + (rows + 1) * gap
        val output = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        canvas.drawColor(0xFFF1F3F5.toInt())
        val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)

        try {
            sources.forEachIndexed { index, uri ->
                val bitmap = decodeBounded(context, uri, 2400)
                try {
                    val col = index % actualColumns
                    val row = index / actualColumns
                    val left = gap + col * (cell + gap)
                    val top = gap + row * (cell + gap)
                    val source = centerCropRect(bitmap.width, bitmap.height, cell, cell)
                    val destination = Rect(left, top, left + cell, top + cell)
                    canvas.drawBitmap(bitmap, source, destination, paint)
                } finally {
                    if (!bitmap.isRecycled) bitmap.recycle()
                }
            }
            val uri = saveToGallery(context, output)
            return Result(uri, width, height, sources.size)
        } finally {
            if (!output.isRecycled) output.recycle()
        }
    }

    private fun decodeBounded(context: Context, uri: Uri, maxSide: Int): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            ?: throw IllegalArgumentException("Không mở được một ảnh đã chọn.")
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Tệp ảnh không hợp lệ." }
        var sample = 1
        while (max(bounds.outWidth / sample, bounds.outHeight / sample) > maxSide) sample *= 2
        val options = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, options)
        } ?: throw IllegalArgumentException("Không giải mã được ảnh.")
    }

    private fun centerCropRect(width: Int, height: Int, targetWidth: Int, targetHeight: Int): Rect {
        val targetRatio = targetWidth.toFloat() / targetHeight
        val sourceRatio = width.toFloat() / height
        return if (sourceRatio > targetRatio) {
            val cropWidth = (height * targetRatio).toInt().coerceIn(1, width)
            val left = (width - cropWidth) / 2
            Rect(left, 0, left + cropWidth, height)
        } else {
            val cropHeight = (width / targetRatio).toInt().coerceIn(1, height)
            val top = (height - cropHeight) / 2
            Rect(0, top, width, top + cropHeight)
        }
    }

    private fun saveToGallery(context: Context, bitmap: Bitmap): Uri {
        val resolver = context.contentResolver
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val name = "TroLyAI_Collage_$stamp.jpg"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/TroLyAI")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
        }
        val collection = MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        val uri = resolver.insert(collection, values)
            ?: throw IllegalStateException("Không tạo được ảnh trong thư viện.")
        try {
            resolver.openOutputStream(uri, "w")?.use { stream ->
                if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 92, stream)) {
                    throw IllegalStateException("Không mã hóa được ảnh JPEG.")
                }
                stream.flush()
            } ?: throw IllegalStateException("Không ghi được ảnh vào thư viện.")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val ready = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
                resolver.update(uri, ready, null, null)
            }
            return uri
        } catch (error: Exception) {
            resolver.delete(uri, null, null)
            throw error
        }
    }
}
