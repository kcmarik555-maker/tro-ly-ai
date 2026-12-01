package vn.trolyai.app

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Small reusable CPU ONNX session holder.
 * Model-specific preprocessing/postprocessing must be implemented by the caller.
 */
internal class OnnxModelSession(
    modelFile: File,
    intraOpThreads: Int = 2
) : AutoCloseable {
    private val closed = AtomicBoolean(false)
    private val options = OrtSession.SessionOptions()
    private val session: OrtSession

    init {
        require(modelFile.isFile && modelFile.canRead() && modelFile.length() > 0L) {
            "Tệp mô hình ONNX không tồn tại hoặc rỗng."
        }
        require(intraOpThreads in 1..4) { "Số luồng CPU phải từ 1 đến 4." }
        options.setIntraOpNumThreads(intraOpThreads)
        session = try {
            environment.createSession(modelFile.absolutePath, options)
        } catch (e: Exception) {
            options.close()
            throw IllegalStateException("Không mở được mô hình ONNX: ${e.message}", e)
        }
    }

    fun inputNames(): Set<String> {
        check(!closed.get()) { "ONNX session đã đóng." }
        return session.inputNames.toSet()
    }

    fun outputNames(): Set<String> {
        check(!closed.get()) { "ONNX session đã đóng." }
        return session.outputNames.toSet()
    }

    fun describeIO(): String {
        check(!closed.get()) { "ONNX session đã đóng." }
        val inputs = session.inputInfo.entries.joinToString("; ") { (name, info) ->
            "$name: $info"
        }
        val outputs = session.outputInfo.entries.joinToString("; ") { (name, info) ->
            "$name: $info"
        }
        return "Inputs [$inputs] | Outputs [$outputs]"
    }

    fun run(inputs: Map<String, ai.onnxruntime.OnnxTensor>): OrtSession.Result {
        check(!closed.get()) { "ONNX session đã đóng." }
        require(inputs.isNotEmpty()) { "Không có tensor đầu vào." }
        val required = session.inputNames
        require(inputs.keys == required) {
            "Tên tensor đầu vào không khớp mô hình. Cần: ${required.joinToString()}, nhận: ${inputs.keys.joinToString()}."
        }
        return session.run(inputs)
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            try {
                session.close()
            } finally {
                options.close()
            }
        }
    }

    companion object {
        private val environment: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    }
}
