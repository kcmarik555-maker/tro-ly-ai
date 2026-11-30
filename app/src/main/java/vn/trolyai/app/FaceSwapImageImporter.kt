package vn.trolyai.app

import android.content.ContentResolver
import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import android.webkit.MimeTypeMap
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.UUID

/**
 * Safe private-cache importer for user-selected face-swap images.
 *
 * Call only with a URI returned by Android's document/photo picker. The picker
 * UI is intentionally owned by the Activity; this class owns bounded copying
 * and basic image validation. No broad storage permission is required.
 */
internal class FaceSwapImageImporter(context: Context) {
    private val appContext = context.applicationContext
    private val resolver: ContentResolver = appContext.contentResolver

    companion object {
        const val MAX_FILE_BYTES = 50L * 1024L * 1024L
        const val MAX_IMAGE_PIXELS = 40_000_000L
        private const val BUFFER_SIZE = 64 * 1024
    }

    @Throws(IOException::class, SecurityException::class)
    fun importImage(uri: Uri): File {
        val mime = resolver.getType(uri)?.lowercase()
            ?: throw IOException("Không xác định được định dạng ảnh.")
        if (!mime.startsWith("image/") || mime == "image/svg+xml" || mime == "image/gif") {
            throw IOException("Chỉ hỗ trợ ảnh tĩnh định dạng raster.")
        }

        val root = File(appContext.cacheDir, "face_swap/imports")
        if (!root.exists() && !root.mkdirs()) {
            throw IOException("Không tạo được thư mục tạm riêng tư.")
        }

        val ext = MimeTypeMap.getSingleton().getExtensionFromMimeType(mime)
            ?.takeIf { it.matches(Regex("[a-zA-Z0-9]{2,5}")) } ?: "img"
        val destination = File(root, "${UUID.randomUUID()}.$ext")
        var total = 0L

        try {
            val input = resolver.openInputStream(uri)
                ?: throw IOException("Không mở được ảnh đã chọn.")
            input.use { stream ->
                FileOutputStream(destination).use { output ->
                    val buffer = ByteArray(BUFFER_SIZE)
                    while (true) {
                        val count = stream.read(buffer)
                        if (count < 0) break
                        total += count
                        if (total > MAX_FILE_BYTES) {
                            throw IOException("Ảnh vượt quá giới hạn 50 MB.")
                        }
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                }
            }

            if (total == 0L) throw IOException("Tệp ảnh rỗng.")
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(destination.absolutePath, bounds)
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
                throw IOException("Tệp không phải ảnh hợp lệ hoặc không được hỗ trợ.")
            }
            val pixels = bounds.outWidth.toLong() * bounds.outHeight.toLong()
            if (pixels > MAX_IMAGE_PIXELS) {
                throw IOException("Ảnh có độ phân giải quá lớn (giới hạn 40 megapixel).")
            }
            return destination
        } catch (failure: Exception) {
            if (destination.exists() && !destination.delete()) {
                failure.addSuppressed(IOException("Không thể xóa ảnh tạm sau khi nhập thất bại: ${destination.name}"))
            }
            throw failure
        }
    }

    /**
     * Import both inputs as one transaction. If the target import fails, remove
     * the already-imported source so a half-created session is not left behind.
     */
    fun importSession(
        sourceUri: Uri,
        targetUri: Uri,
        mode: FaceSwapSession.Mode = FaceSwapSession.Mode.AUTO
    ): FaceSwapSession.Request {
        val source = importImage(sourceUri)
        var target: File? = null
        try {
            val importedTarget = importImage(targetUri)
            target = importedTarget
            val request = FaceSwapSession.Request(
                sourceImagePath = source.absolutePath,
                targetImagePath = importedTarget.absolutePath,
                mode = mode
            )
            when (val validation = FaceSwapSession.validate(request)) {
                is FaceSwapSession.Validation.Valid -> return validation.request
                is FaceSwapSession.Validation.Invalid -> throw IOException(validation.reason)
            }
        } catch (failure: Exception) {
            if (source.exists() && !source.delete()) {
                failure.addSuppressed(IOException("Không thể xóa ảnh nguồn tạm sau khi tạo phiên thất bại."))
            }
            if (target?.exists() == true && !target.delete()) {
                failure.addSuppressed(IOException("Không thể xóa ảnh đích tạm sau khi tạo phiên thất bại."))
            }
            throw failure
        }
    }

    /** Remove only this feature's imported temporary images. */
    @Throws(IOException::class)
    fun clearImportedImages() {
        val root = File(appContext.cacheDir, "face_swap/imports")
        if (!root.exists()) return
        if (!root.isDirectory) {
            throw IOException("Đường dẫn ảnh tạm không phải thư mục.")
        }
        val files = root.listFiles()
            ?: throw IOException("Không thể liệt kê ảnh tạm cần dọn dẹp.")
        val unexpected = files.filterNot { it.isFile }
        if (unexpected.isNotEmpty()) {
            throw IOException("Thư mục ảnh tạm chứa ${unexpected.size} mục không phải tệp; không tự ý xóa thư mục con.")
        }
        val failed = files.filter { !it.delete() && it.exists() }
        if (failed.isNotEmpty()) {
            throw IOException("Không thể xóa ${failed.size} ảnh tạm.")
        }
    }
}
