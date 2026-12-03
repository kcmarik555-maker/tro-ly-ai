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

/**
 * Secure downloader for the pinned FaceFusion SCRFD 2.5G detector.
 * A model is made visible only after exact byte-count and SHA-256 validation.
 */
internal class ScrfdModelStore(context: Context) {
    private val modelDir = File(context.applicationContext.filesDir, "face_swap/models")
    val modelFile: File get() = File(modelDir, "scrfd_2.5g.onnx")

    companion object {
        const val MODEL_URL =
            "https://huggingface.co/facefusion/models-3.0.0/resolve/728b9659bd9691bf32cbf7f61af478d94b7ba81e/scrfd_2.5g.onnx"
        const val EXPECTED_BYTES = 3_295_067L
        const val SHA256 = "2c07342347cef21a619c49dd5664fb8c09570ae9eda5bff3e385c11eafc45ada"
        private const val MAX_BYTES = 5L * 1024L * 1024L
        private const val MAX_REDIRECTS = 5
    }

    fun isReady(): Boolean = modelFile.isFile &&
        modelFile.length() == EXPECTED_BYTES &&
        sha256(modelFile) == SHA256

    @Synchronized
    fun download(onProgress: (Long, Long) -> Unit = { _, _ -> }): File {
        if (isReady()) return modelFile
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw IllegalStateException("Không tạo được thư mục mô hình SCRFD.")
        }
        val temp = File.createTempFile("scrfd-2.5g-", ".part", modelDir)
        var connection: HttpURLConnection? = null
        try {
            var currentUrl = URL(MODEL_URL)
            var redirects = 0
            while (true) {
                validateUrl(currentUrl)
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
                        ?: throw IllegalStateException("Máy chủ mô hình chuyển hướng thiếu URL.")
                    require(redirects < MAX_REDIRECTS) { "Máy chủ chuyển hướng quá số lần cho phép." }
                    val next = URL(currentUrl, location)
                    connection.disconnect()
                    connection = null
                    validateUrl(next)
                    currentUrl = next
                    redirects++
                    continue
                }
                require(status in 200..299) { "Máy chủ SCRFD trả HTTP $status." }
                break
            }

            val active = requireNotNull(connection)
            require(active.contentLengthLong == EXPECTED_BYTES) {
                "Kích thước mô hình SCRFD từ máy chủ không khớp."
            }
            val digest = MessageDigest.getInstance("SHA-256")
            var total = 0L
            active.inputStream.use { input ->
                FileOutputStream(temp).use { output ->
                    val buffer = ByteArray(32 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        total += count
                        require(total <= MAX_BYTES) { "Mô hình SCRFD vượt giới hạn tải xuống." }
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                        onProgress(total, EXPECTED_BYTES)
                    }
                    output.fd.sync()
                }
            }
            require(total == EXPECTED_BYTES) { "Tệp SCRFD tải về thiếu dữ liệu hoặc sai kích thước." }
            val actual = digest.digest().joinToString("") { "%02x".format(it) }
            require(actual == SHA256) { "SHA-256 SCRFD không khớp; đã từ chối mô hình." }

            try {
                Files.move(
                    temp.toPath(), modelFile.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING
                )
            } catch (unsupported: AtomicMoveNotSupportedException) {
                throw IllegalStateException(
                    "Bộ nhớ không hỗ trợ thay mô hình nguyên tử; giữ nguyên tệp cũ.",
                    unsupported
                )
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
        val trustedHost = host == "huggingface.co" ||
            host.endsWith(".huggingface.co") ||
            host == "hf.co" || host.endsWith(".hf.co")
        require(url.protocol.equals("https", true) && trustedHost &&
            (url.port == -1 || url.port == 443) && url.userInfo == null) {
            "URL tải SCRFD phải là HTTPS từ máy chủ Hugging Face được phép."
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
