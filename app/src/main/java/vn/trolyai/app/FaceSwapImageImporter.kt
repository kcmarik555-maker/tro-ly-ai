package vn.trolyai.app

import android.content.ContentResolver
import android.content.Context
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import android.webkit.MimeTypeMap
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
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
        val declaredMime = resolver.getType(uri)?.lowercase()
        val displayName = resolver.query(
            uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null
        )?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(0) else null
        }.orEmpty()
        // Some document providers incorrectly label WebP as application/octet-stream.
        // Trust the .webp extension only as a MIME fallback; BitmapFactory below
        // still has to decode the actual file successfully before it is accepted.
        val mime = declaredMime?.takeIf { it.startsWith("image/") }
            ?: if (displayName.substringAfterLast('.', "").equals("webp", ignoreCase = true)) {
                "image/webp"
            } else {
                throw IOException("Không xác định được định dạng ảnh. Hỗ trợ JPEG, PNG và WEBP.")
            }
        if (!mime.startsWith("image/") || mime == "image/svg+xml" || mime == "image/gif") {
            throw IOException("Chỉ hỗ trợ ảnh tĩnh raster: JPEG, PNG, WEBP và các định dạng ảnh Android giải mã được.")
        }

        val root = File(appContext.cacheDir, "face_swap/imports")
        if (!root.exists() && !root.mkdirs()) {
            throw IOException("Không tạo được thư mục tạm riêng tư.")
        }

        val ext = MimeTypeMap.getSingleton().getExtensionFromMimeType(mime)
            ?.takeIf { it.matches(Regex("[a-zA-Z0-9]{2,5}")) }
            ?: displayName.substringAfterLast('.', "").takeIf { it.equals("webp", true) }
            ?: "img"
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
            if (mime == "image/webp" && isAnimatedWebp(destination)) {
                throw IOException("WEBP động chưa được hỗ trợ trong luồng ảnh tĩnh. Hãy xuất thành GIF hoặc MP4 để giữ chuyển động.")
            }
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
     * Detect the animation chunks in a RIFF WebP container before BitmapFactory
     * decodes only its poster/first frame. Animated WebP must never be silently
     * flattened and presented as if the complete animation were imported.
     */
    private fun isAnimatedWebp(file: File): Boolean {
        return RandomAccessFile(file, "r").use { input ->
            if (input.length() < 12L) return@use false
            val riff = ByteArray(4)
            input.readFully(riff)
            if (!riff.contentEquals("RIFF".toByteArray(Charsets.US_ASCII))) return@use false
            input.seek(8L)
            val webp = ByteArray(4)
            input.readFully(webp)
            if (!webp.contentEquals("WEBP".toByteArray(Charsets.US_ASCII))) return@use false

            var offset = 12L
            val fileLength = input.length()
            while (offset + 8L <= fileLength) {
                input.seek(offset)
                val chunkId = ByteArray(4)
                input.readFully(chunkId)
                val chunkName = String(chunkId, Charsets.US_ASCII)
                val sizeBytes = ByteArray(4)
                input.readFully(sizeBytes)
                val chunkSize = (sizeBytes[0].toLong() and 0xff) or
                    ((sizeBytes[1].toLong() and 0xff) shl 8) or
                    ((sizeBytes[2].toLong() and 0xff) shl 16) or
                    ((sizeBytes[3].toLong() and 0xff) shl 24)
                if (chunkSize < 0L || offset + 8L + chunkSize > fileLength) return@use false
                if (chunkName == "ANIM" || chunkName == "ANMF") return@use true
                if (chunkName == "VP8X" && chunkSize >= 1L) {
                    input.seek(offset + 8L)
                    val flags = input.read()
                    if (flags >= 0 && (flags and 0x02) != 0) return@use true
                }
                offset += 8L + chunkSize + (chunkSize and 1L)
            }
            false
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
