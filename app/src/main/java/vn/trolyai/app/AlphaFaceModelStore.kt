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
 * User-initiated downloader for the pinned FaceFusion AlphaFace 256 model.
 *
 * The 555 MB Non-Commercial model is never bundled in the APK. It is stored
 * only in app-private storage and promoted after exact size + SHA-256 checks.
 */
internal class AlphaFaceModelStore(context: Context) {
    private val modelDir = File(context.applicationContext.filesDir, "face_swap/models")
    val modelFile: File get() = File(modelDir, "alphaface_256.onnx")

    companion object {
        const val MODEL_URL =
            "https://huggingface.co/facefusion/models-3.9.0/resolve/d7d7b8ae2d3dda1ac514df46c01881f0f220b192/alphaface_256.onnx"
        const val EXPECTED_BYTES = 555_624_110L
        const val SHA256 = "efcca3ffa1c28b75a007f689b39f7d4716c02810e7fa72d892e175f0b058a2e2"
        private const val MAX_BYTES = 600L * 1024L * 1024L
        private const val MAX_REDIRECTS = 5
        private const val BUFFER_BYTES = 128 * 1024
    }

    fun isReady(): Boolean = modelFile.isFile &&
        modelFile.length() == EXPECTED_BYTES && sha256(modelFile) == SHA256

    /**
     * Call on a background dispatcher. Progress is bytes downloaded / exact bytes.
     * A previously valid model is preserved unless the replacement verifies.
     */
    @Synchronized
    fun download(onProgress: (Long, Long) -> Unit = { _, _ -> }): File {
        if (isReady()) return modelFile
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw IllegalStateException("Không tạo được thư mục mô hình AlphaFace.")
        }
        val usable = modelDir.usableSpace
        require(usable >= EXPECTED_BYTES + 32L * 1024L * 1024L) {
            "Không đủ dung lượng trống để tải và xác minh AlphaFace (cần khoảng 560 MB trở lên)."
        }

        val temp = File.createTempFile("alphaface-256-", ".part", modelDir)
        var connection: HttpURLConnection? = null
        try {
            var current = URL(MODEL_URL)
            var redirects = 0
            while (true) {
                validateUrl(current)
                connection = (current.openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 20_000
                    readTimeout = 120_000
                    instanceFollowRedirects = false
                    setRequestProperty("User-Agent", "TroLyAI-Android/1.0")
                }
                val status = connection.responseCode
                if (status in 300..399) {
                    val location = connection.getHeaderField("Location")
                        ?: throw IllegalStateException("Máy chủ AlphaFace chuyển hướng thiếu URL.")
                    require(redirects < MAX_REDIRECTS) {
                        "Máy chủ AlphaFace chuyển hướng quá số lần cho phép."
                    }
                    val next = URL(current, location)
                    connection.disconnect()
                    connection = null
                    validateUrl(next)
                    current = next
                    redirects++
                    continue
                }
                require(status in 200..299) { "Máy chủ AlphaFace trả HTTP $status." }
                break
            }

            val active = requireNotNull(connection)
            require(active.contentLengthLong == EXPECTED_BYTES) {
                "Kích thước AlphaFace từ máy chủ không khớp."
            }
            val digest = MessageDigest.getInstance("SHA-256")
            var total = 0L
            active.inputStream.use { input ->
                FileOutputStream(temp).use { output ->
                    val buffer = ByteArray(BUFFER_BYTES)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        total = Math.addExact(total, count.toLong())
                        require(total <= MAX_BYTES) { "AlphaFace vượt giới hạn tải xuống." }
                        digest.update(buffer, 0, count)
                        output.write(buffer, 0, count)
                        onProgress(total, EXPECTED_BYTES)
                    }
                    output.fd.sync()
                }
            }
            require(total == EXPECTED_BYTES) {
                "Tệp AlphaFace thiếu dữ liệu hoặc sai kích thước."
            }
            val actual = digest.digest().joinToString("") { "%02x".format(it) }
            require(actual == SHA256) {
                "SHA-256 AlphaFace không khớp; đã từ chối mô hình."
            }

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
            "URL AlphaFace phải là HTTPS từ máy chủ Hugging Face được phép."
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered().use { input ->
            val buffer = ByteArray(BUFFER_BYTES)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
