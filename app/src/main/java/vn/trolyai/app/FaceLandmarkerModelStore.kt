package vn.trolyai.app

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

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
        val temp = File(modelDir, "face_landmarker.task.part")
        var connection: HttpURLConnection? = null
        try {
            connection = (URL(MODEL_URL).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 15_000
                readTimeout = 30_000
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "TroLyAI-Android/1.0")
            }
            val status = connection.responseCode
            require(status in 200..299) { "Máy chủ mô hình trả HTTP $status." }
            require(connection.url.protocol.equals("https", true) &&
                connection.url.host.equals("storage.googleapis.com", true)) {
                "Máy chủ chuyển hướng không hợp lệ."
            }
            val declared = connection.contentLengthLong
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
            if (modelFile.exists() && !modelFile.delete()) {
                throw IllegalStateException("Không thay được mô hình cũ.")
            }
            check(temp.renameTo(modelFile)) { "Không thể lưu mô hình đã xác minh." }
            return modelFile
        } catch (error: Exception) {
            temp.delete()
            throw error
        } finally {
            connection?.disconnect()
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
