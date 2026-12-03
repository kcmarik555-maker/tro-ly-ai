package vn.trolyai.app

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/** Downloads the exact FaceFusion ArcFace model and verifies it before use. */
internal class ArcFaceModelStore(context: Context) {
    private val modelDir = File(context.applicationContext.filesDir, "face_swap/models")
    val modelFile: File get() = File(modelDir, "arcface_w600k_r50.onnx")

    companion object {
        const val MODEL_URL =
            "https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/arcface_w600k_r50.onnx"
        const val EXPECTED_BYTES = 174_388_474L
        const val SHA256 = "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1"
        private const val MAX_BYTES = 180L * 1024L * 1024L
        private const val MAX_REDIRECTS = 5
    }

    fun isReady(): Boolean = modelFile.isFile &&
        modelFile.length() == EXPECTED_BYTES && sha256(modelFile) == SHA256

    @Synchronized
    fun download(onProgress: (Long, Long) -> Unit = { _, _ -> }): File {
        if (isReady()) return modelFile
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw IllegalStateException("Không tạo được thư mục mô hình ArcFace.")
        }
        val temp = File.createTempFile("arcface-r50-", ".part", modelDir)
        var connection: HttpURLConnection? = null
        try {
            var current = URL(MODEL_URL)
            var redirects = 0
            while (true) {
                validateUrl(current)
                connection = (current.openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 15_000
                    readTimeout = 60_000
                    instanceFollowRedirects = false
                    setRequestProperty("User-Agent", "TroLyAI-Android/1.0")
                }
                val status = connection.responseCode
                if (status in 300..399) {
                    val location = connection.getHeaderField("Location")
                        ?: throw IllegalStateException("Máy chủ ArcFace chuyển hướng thiếu URL.")
                    require(redirects < MAX_REDIRECTS) { "Máy chủ chuyển hướng quá số lần cho phép." }
                    val next = URL(current, location)
                    connection.disconnect()
                    connection = null
                    validateUrl(next)
                    current = next
                    redirects++
                    continue
                }
                require(status in 200..299) { "Máy chủ ArcFace trả HTTP $status." }
                break
            }
            val active = requireNotNull(connection)
            require(active.contentLengthLong == EXPECTED_BYTES) {
                "Kích thước ArcFace từ máy chủ không khớp."
            }
            val digest = MessageDigest.getInstance("SHA-256")
            var total = 0L
            active.inputStream.use { input ->
                FileOutputStream(temp).use { output ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        total += count
                        require(total <= MAX_BYTES) { "ArcFace vượt giới hạn tải xuống." }
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                        onProgress(total, EXPECTED_BYTES)
                    }
                    output.fd.sync()
                }
            }
            require(total == EXPECTED_BYTES) { "Tệp ArcFace thiếu dữ liệu hoặc sai kích thước." }
            val actual = digest.digest().joinToString("") { "%02x".format(it) }
            require(actual == SHA256) { "SHA-256 ArcFace không khớp; đã từ chối mô hình." }
            try {
                Files.move(temp.toPath(), modelFile.toPath(),
                    StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            } catch (unsupported: AtomicMoveNotSupportedException) {
                throw IllegalStateException(
                    "Bộ nhớ không hỗ trợ thay mô hình nguyên tử; giữ nguyên tệp cũ.", unsupported)
            }
            return modelFile
        } catch (error: Exception) {
            temp.delete()
            throw error
        } finally {
            connection?.disconnect()
        }
    }

    private fun validateUrl(url: URL) {
        val host = url.host.lowercase()
        require(url.protocol.equals("https", true) &&
            (host == "huggingface.co" || host.endsWith(".huggingface.co") ||
                host == "hf.co" || host.endsWith(".hf.co")) &&
            (url.port == -1 || url.port == 443) && url.userInfo == null) {
            "URL ArcFace phải là HTTPS từ máy chủ Hugging Face được phép."
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
