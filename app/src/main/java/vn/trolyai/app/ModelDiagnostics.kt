package vn.trolyai.app

import android.os.StatFs
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream

/** Read-only diagnostics for the private GGUF model store. */
object ModelDiagnostics {
    fun inspect(
        modelDir: File,
        selectedPath: String?,
        nativeAvailable: Boolean,
        modelLoaded: Boolean,
        availableRamBytes: Long,
        totalRamBytes: Long,
        lowMemory: Boolean,
        appMemoryClassMb: Int,
        modelInfo: String? = null
    ): String {
        val checks = JSONArray()
        var errors = 0
        var warnings = 0
        fun add(name: String, status: String, detail: String) {
            checks.put(JSONObject().put("name", name).put("status", status).put("detail", detail))
            if (status == "error") errors++
            if (status == "warning") warnings++
        }

        val dirOk = modelDir.exists() || modelDir.mkdirs()
        add("Kho mô hình", if (dirOk && modelDir.isDirectory && modelDir.canRead()) "ok" else "error",
            if (dirOk && modelDir.isDirectory && modelDir.canRead()) "Thư mục riêng của ứng dụng có thể đọc."
            else "Không thể tạo hoặc đọc thư mục models.")

        val files = if (modelDir.isDirectory) modelDir.listFiles() ?: emptyArray() else emptyArray()
        val gguf = files.filter { it.isFile && it.extension.equals("gguf", true) }
        val selected = selectedPath?.let { File(it).canonicalFile }
        val selectedInside = try {
            selected != null && selected.parentFile == modelDir.canonicalFile
        } catch (_: Exception) { false }
        val selectedFile = if (selectedInside) selected else null

        add("Danh sách GGUF", if (gguf.isNotEmpty()) "ok" else "warning",
            if (gguf.isNotEmpty()) "Tìm thấy ${gguf.size} tệp GGUF trong kho."
            else "Chưa tìm thấy tệp .gguf. Hãy nhập mô hình bằng nút Thêm mô hình GGUF.")

        val temp = files.filter { it.name.endsWith(".tmp", true) }
        val backup = files.filter { it.name.endsWith(".backup", true) }
        add("Tệp nhập dở dang", if (temp.isEmpty() && backup.isEmpty()) "ok" else "warning",
            if (temp.isEmpty() && backup.isEmpty()) "Không phát hiện tệp tạm hoặc bản sao lưu tồn đọng."
            else "Có ${temp.size} tệp .tmp và ${backup.size} tệp .backup; lần nhập trước có thể bị gián đoạn.")

        if (selectedPath.isNullOrBlank()) {
            add("Mô hình đang chọn", "warning", "Chưa chọn mô hình mặc định.")
        } else if (selectedFile == null || !selectedFile.isFile) {
            add("Mô hình đang chọn", "error", "Đường dẫn đã lưu không còn tồn tại hoặc nằm ngoài kho mô hình. Hãy chọn lại GGUF.")
        } else {
            val length = selectedFile.length()
            val headerOk = try {
                FileInputStream(selectedFile).use { input ->
                    val magic = ByteArray(4)
                    var offset = 0
                    while (offset < 4) {
                        val n = input.read(magic, offset, 4 - offset)
                        if (n < 0) break
                        offset += n
                    }
                    offset == 4 && String(magic, Charsets.US_ASCII) == "GGUF"
                }
            } catch (_: Exception) { false }
            val validSize = length >= 1024L * 1024L
            add("Tệp mô hình", if (headerOk && validSize && selectedFile.canRead()) "ok" else "error",
                when {
                    !selectedFile.canRead() -> "Không có quyền đọc tệp mô hình."
                    !validSize -> "Tệp quá nhỏ hoặc rỗng (${length} byte). Có thể tải chưa hoàn tất."
                    !headerOk -> "Sai chữ ký GGUF. Tệp có thể hỏng hoặc không phải mô hình GGUF."
                    else -> "${selectedFile.name} — ${"%.2f".format(java.util.Locale.US, length / 1073741824.0)} GB; chữ ký GGUF hợp lệ."
                })
        }

        val free = try { StatFs(modelDir.absolutePath).availableBytes } catch (_: Exception) { -1L }
        add("Dung lượng lưu trữ", if (free < 0) "warning" else if (free < 512L * 1024L * 1024L) "warning" else "ok",
            if (free < 0) "Không đọc được dung lượng trống."
            else "Còn ${"%.2f".format(java.util.Locale.US, free / 1073741824.0)} GB trống.")

        val ramGb = availableRamBytes / 1073741824.0
        val totalGb = totalRamBytes / 1073741824.0
        val selectedBytes = selectedFile?.takeIf { it.isFile }?.length() ?: 0L
        val estimatedNeed = if (selectedBytes > 0L) (selectedBytes * 1.3).toLong() + 700L * 1024L * 1024L else 0L
        val ramStatus = when {
            availableRamBytes <= 0L -> "warning"
            lowMemory || availableRamBytes < 1024L * 1024L * 1024L -> "error"
            estimatedNeed > 0L && availableRamBytes < estimatedNeed -> "warning"
            availableRamBytes < 2L * 1024L * 1024L * 1024L -> "warning"
            else -> "ok"
        }
        val ramDetail = if (availableRamBytes <= 0L) "Không đọc được RAM khả dụng."
            else "RAM khả dụng toàn hệ thống lúc kiểm tra: ${"%.2f".format(java.util.Locale.US, ramGb)} GB / tổng ${"%.2f".format(java.util.Locale.US, totalGb)} GB; Android báo lowMemory=$lowMemory; memoryClass ứng dụng=$appMemoryClassMb MB." +
                if (estimatedNeed > 0L) " Ước tính sơ bộ cho tệp GGUF đã chọn và phần phụ trợ: ${"%.2f".format(java.util.Locale.US, estimatedNeed / 1073741824.0)} GB (không phải phép đo chính xác)." else ""
        add("RAM thực tế", ramStatus, ramDetail)

        add("Thư viện llama.cpp", if (nativeAvailable) "ok" else "error",
            if (nativeAvailable) "Thư viện native đã nạp." else "Không nạp được libtrolyai_native.so hoặc thư viện phụ thuộc.")
        if (modelLoaded && !modelInfo.isNullOrBlank()) {
            val meta = modelInfo.lineSequence().mapNotNull { line ->
                val p = line.indexOf('=')
                if (p > 0) line.substring(0, p) to line.substring(p + 1) else null
            }.toMap()
            val params = meta["parameters"]?.toLongOrNull()
            val paramText = params?.let {
                when {
                    it >= 1_000_000_000L -> "%.2fB".format(java.util.Locale.US, it / 1_000_000_000.0)
                    it >= 1_000_000L -> "%.1fM".format(java.util.Locale.US, it / 1_000_000.0)
                    else -> it.toString()
                }
            } ?: "chưa xác định"
            val identity = listOfNotNull(meta["name"]?.takeIf { it.isNotBlank() },
                meta["description"]?.takeIf { it.isNotBlank() }).distinct().joinToString(" — ")
            val detail = "Kiến trúc: ${meta["architecture"]?.ifBlank { "không rõ" } ?: "không đọc được"}; tham số: $paramText; GGUF file_type: ${meta["file_type"]?.ifBlank { "không rõ" } ?: "không đọc được"}." +
                if (identity.isNotBlank()) " Nhận diện: $identity." else ""
            add("Nhận diện mô hình thực tế", if (meta["architecture"].isNullOrBlank()) "warning" else "ok", detail)
        } else if (modelLoaded) {
            add("Nhận diện mô hình thực tế", "warning", "Mô hình đã nạp nhưng chưa lấy được metadata từ llama.cpp.")
        }

        add("Trạng thái nạp", if (modelLoaded) "ok" else "warning",
            if (modelLoaded) "Mô hình đang được nạp trong RAM."
            else "Chưa có mô hình trong RAM; cần chọn Offline và nạp mô hình trước khi chat.")

        val advice = when {
            errors > 0 -> "Phát hiện lỗi kho mô hình, RAM quá thấp hoặc thư viện. Giải phóng RAM/đóng ứng dụng nền nếu cần, rồi chạy chẩn đoán lại."
            warnings > 0 -> "Chưa thấy lỗi nghiêm trọng. Kiểm tra các cảnh báo; nếu chat vẫn treo, cần lấy log lúc nạp và sinh token."
            else -> "Các kiểm tra cơ bản đều đạt. Chẩn đoán này chưa thay thế kiểm thử suy luận thực tế."
        }
        return JSONObject().put("errorCount", errors).put("warningCount", warnings)
            .put("checks", checks).put("advice", advice).toString()
    }
}
