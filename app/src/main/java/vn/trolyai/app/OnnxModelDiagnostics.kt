package vn.trolyai.app

import java.io.File
import java.io.FileInputStream
import java.nio.file.Files
import java.security.MessageDigest

/**
 * Model-agnostic ONNX inspection and session-provider reporting.
 * Reports file identity and graph I/O metadata; it does not infer model purpose,
 * preprocess inputs, execute inference, or certify model licenses.
 */
internal object OnnxModelDiagnostics {
    data class Report(
        val fileName: String,
        val sizeBytes: Long,
        val sha256: String,
        val intraOpThreads: Int,
        val executionBackend: String,
        val inputNames: List<String>,
        val outputNames: List<String>,
        val ioDescription: String
    ) {
        fun toPlainText(): String = buildString {
            appendLine("ONNX model inspection (metadata only)")
            appendLine("File: " + fileName)
            appendLine("Size: " + sizeBytes + " bytes")
            appendLine("SHA-256: " + sha256)
            appendLine("Execution provider: " + executionBackend)
            appendLine("Intra-op threads: " + intraOpThreads)
            appendLine("Inputs (" + inputNames.size + "): " + inputNames.joinToString())
            appendLine("Outputs (" + outputNames.size + "): " + outputNames.joinToString())
            append("Graph I/O: " + ioDescription)
        }
    }

    fun inspect(modelFile: File, intraOpThreads: Int = 2): Report {
        require(!Files.isSymbolicLink(modelFile.toPath())) {
            "Không chấp nhận tệp mô hình là symbolic link."
        }
        require(modelFile.isFile && modelFile.canRead() && modelFile.length() > 0L) {
            "Tệp mô hình ONNX không tồn tại, không đọc được hoặc rỗng."
        }
        require(intraOpThreads in 1..4) { "Số luồng CPU phải từ 1 đến 4." }

        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(modelFile).use { input ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                if (count > 0) digest.update(buffer, 0, count)
            }
        }
        val hash = digest.digest().joinToString("") { "%02x".format(it) }

        OnnxModelSession(modelFile, intraOpThreads).use { session ->
            val inputs = session.inputNames().sorted()
            val outputs = session.outputNames().sorted()
            return Report(
                fileName = modelFile.name,
                sizeBytes = modelFile.length(),
                sha256 = hash,
                intraOpThreads = intraOpThreads,
                executionBackend = session.executionBackendDescription(),
                inputNames = inputs,
                outputNames = outputs,
                ioDescription = session.describeIO()
            )
        }
    }
}