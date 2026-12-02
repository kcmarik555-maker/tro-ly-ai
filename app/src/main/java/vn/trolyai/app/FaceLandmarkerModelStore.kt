package vn.trolyai.app

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Downloads the Face Landmarker task into app-private storage.
 * The pinned digest is checked before the model becomes visible to inference.
 */
internal class FaceLandmarkerModelStore(context: Context) {
    private val modelDir = File(context.filesDir, "face_swap/models")
    val modelFile: File get() = File(modelDir, "face_landmarker.task")

    companion object {
        const val MODEL_URL =
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        const val EXPECTED_BYTES = 3_758_596L
        const val SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
        private const val MAX_BYTES = 5L * 1024L * 1024L
        private const val MAX_REDIRECTS = 3
        private const val ALLOWED_HOST = "storage.googleapis.com"
    }

    fun isReady(): Boolean = modelFile.isFile &&
        modelFile.length() == EXPECTED_BYTES &&
        sha256(modelFile) == SHA256

    @Synchronized
    fun download(onProgress: (Long, Long) -> Unit = { _, _ -> }): File {
        if (isReady()) return modelFile
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw IllegalStateException("Không tạo được thư mục mô hình Face Landmarker.")
        }
        val temp = File.createTempFile("face_landmarker-", ".part", modelDir)
        var connection: HttpURLConnection? = null
        try {
            var currentUrl = URL(MODEL_URL)
            var redirects = 0
            while (true) {
                validateDownloadUrl(currentUrl)
                connection = (currentUrl.openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 15_000
                    readTimeout = 30_000
                    instanceFollowRedirects = false
                    setRequestProperty("User-Agent", "TroLyAI-Android/1.0")
                }
                val status = connection.responseCode
                if (status in 300..399) {
                    val location = connection.getHeaderField("Location")
                        ?: throw IllegalStateException("Máy chủ chuyển hướng thiếu địa chỉ đích.")
                    require(redirects < MAX_REDIRECTS) { "Máy chủ chuyển hướng quá số lần cho phép." }
                    val nextUrl = URL(currentUrl, location)
                    connection.disconnect()
                    connection = null
                    validateDownloadUrl(nextUrl)
                    currentUrl = nextUrl
                    redirects++
                    continue
                }
                require(status in 200..299) { "Máy chủ mô hình trả HTTP $status." }
                break
            }

            val declared = connection!!.contentLengthLong
            require(declared == EXPECTED_BYTES) { "Kích thước mô hình không khớp bản đã ghim." }
            val digest = MessageDigest.getInstance("SHA-256")
            var total = 0L
            connection.inputStream.use { input ->
                FileOutputStream(temp).use { output ->
                    val buffer = ByteArray(32 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        total += count
                        require(total <= MAX_BYTES) { "Mô hình vượt giới hạn tải xuống." }
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                        onProgress(total, EXPECTED_BYTES)
                    }
                    output.fd.sync()
                }
            }
            require(total == EXPECTED_BYTES) { "Tệp mô hình tải về bị thiếu hoặc sai kích thước." }
            val actualHash = digest.digest().joinToString("") { "%02x".format(it) }
            require(actualHash == SHA256) { "SHA-256 mô hình không khớp; đã từ chối tệp tải về." }

            // Replace atomically: if the filesystem cannot guarantee it, keep the old file.
            try {
                Files.move(
                    temp.toPath(),
                    modelFile.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING
                )
            } catch (unsupported: AtomicMoveNotSupportedException) {
                throw IllegalStateException("Bộ nhớ không hỗ trợ thay mô hình nguyên tử; giữ nguyên tệp cũ.", unsupported)
            }
            return modelFile
        } catch (error: Exception) {
            temp.delete()
            throw error
        } finally {
            connection?.disconnect()
        }
    }

    private fun validateDownloadUrl(url: URL) {
        require(url.protocol.equals("https", true) &&
            url.host.equals(ALLOWED_HOST, true) &&
            (url.port == -1 || url.port == 443) &&
            url.userInfo == null) {
            "Máy chủ tải mô hình không nằm trong danh sách HTTPS được phép."
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(32 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
