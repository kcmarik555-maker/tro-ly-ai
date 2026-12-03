package vn.trolyai.app

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer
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
        val inputs = describeNodes(session.inputInfo)
        val outputs = describeNodes(session.outputInfo)
        return "Inputs [$inputs] | Outputs [$outputs]"
    }

    private fun describeNodes(nodes: Map<String, ai.onnxruntime.NodeInfo>): String =
        nodes.entries.sortedBy { it.key }.joinToString("; ") { (name, node) ->
            val info = node.info
            if (info is TensorInfo) {
                val shape = info.shape.joinToString(prefix = "[", postfix = "]")
                val dimensions = info.dimensionNames
                    .filter { it.isNotBlank() }
                    .joinToString(prefix = "[", postfix = "]")
                val dimensionText = if (dimensions == "[]") "" else ", dimensionNames=$dimensions"
                "$name: tensor(type=${info.type}, onnxType=${info.onnxType}, shape=$shape$dimensionText, elements=${info.numElements})"
            } else {
                "$name: ${info.javaClass.simpleName}($info)"
            }
        }

    /**
     * Executes a shape-only smoke benchmark using zero-filled FLOAT inputs.
     * This verifies graph execution, not model semantics or face-swap quality.
     * Dynamic shapes and non-FLOAT inputs are rejected rather than guessed.
     */
    data class SmokeBenchmark(
        val warmupRuns: Int,
        val measuredRuns: Int,
        val medianMillis: Double,
        val p95Millis: Double,
        val inputDescription: String,
        val outputNames: List<String>
    ) {
        fun toPlainText(): String = buildString {
            appendLine("ONNX CPU smoke benchmark (zero inputs; not a task-quality test)")
            appendLine("Warm-up runs: $warmupRuns")
            appendLine("Measured runs: $measuredRuns")
            appendLine("Median: %.2f ms".format(java.util.Locale.US, medianMillis))
            appendLine("P95: %.2f ms".format(java.util.Locale.US, p95Millis))
            appendLine("Inputs: $inputDescription")
            append("Outputs: " + outputNames.joinToString())
        }
    }

    fun benchmarkZeroInputs(warmupRuns: Int = 1, measuredRuns: Int = 5): SmokeBenchmark {
        check(!closed.get()) { "ONNX session đã đóng." }
        require(warmupRuns in 0..5) { "Số lượt khởi động phải từ 0 đến 5." }
        require(measuredRuns in 1..20) { "Số lượt đo phải từ 1 đến 20." }

        val tensors = linkedMapOf<String, ai.onnxruntime.OnnxTensor>()
        try {
            var totalElements = 0L
            val descriptions = mutableListOf<String>()
            session.inputInfo.entries.sortedBy { it.key }.forEach { (name, node) ->
                val info = node.info as? TensorInfo
                    ?: throw IllegalArgumentException("Đầu vào '$name' không phải tensor.")
                require(info.type == ai.onnxruntime.OnnxJavaType.FLOAT) {
                    "Đầu vào '$name' có kiểu ${info.type}; smoke test hiện chỉ hỗ trợ FLOAT."
                }
                val shape = info.shape
                require(shape.isNotEmpty() && shape.all { it > 0L }) {
                    "Đầu vào '$name' có shape động hoặc không hợp lệ; không tự đoán kích thước."
                }
                val count = shape.fold(1L) { acc, dim -> Math.multiplyExact(acc, dim) }
                totalElements = Math.addExact(totalElements, count)
                require(totalElements <= 4_000_000L) {
                    "Smoke test cần hơn 4 triệu phần tử FLOAT; dừng để tránh cấp phát RAM lớn."
                }
                val buffer = java.nio.FloatBuffer.allocate(count.toInt())
                tensors[name] = ai.onnxruntime.OnnxTensor.createTensor(environment, buffer, shape)
                descriptions += "$name=${shape.joinToString(prefix = "[", postfix = "]")}"
            }
            require(tensors.isNotEmpty()) { "Mô hình không có đầu vào tensor để chạy smoke test." }

            repeat(warmupRuns) {
                session.run(tensors).use { }
            }
            val samples = ArrayList<Double>(measuredRuns)
            repeat(measuredRuns) {
                val start = System.nanoTime()
                session.run(tensors).use { }
                samples += (System.nanoTime() - start) / 1_000_000.0
            }
            val sorted = samples.sorted()
            val median = if (sorted.size % 2 == 0) {
                (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
            } else sorted[sorted.size / 2]
            val p95Index = kotlin.math.ceil(sorted.size * 0.95).toInt().coerceAtMost(sorted.size) - 1
            return SmokeBenchmark(
                warmupRuns = warmupRuns,
                measuredRuns = measuredRuns,
                medianMillis = median,
                p95Millis = sorted[p95Index],
                inputDescription = descriptions.joinToString("; "),
                outputNames = session.outputNames.sorted()
            )
        } finally {
            tensors.values.forEach { runCatching { it.close() } }
        }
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

    /**
     * Runs a single FLOAT input and copies named FLOAT outputs before the
     * OrtSession.Result is closed. Output names are kept explicit by callers;
     * this avoids relying on unordered Set iteration for multi-head models.
     */
    fun runSingleFloatInput(
        inputName: String,
        data: FloatBuffer,
        shape: LongArray,
        expectedOutputNames: List<String>
    ): Map<String, FloatArray> {
        check(!closed.get()) { "ONNX session đã đóng." }
        require(session.inputNames == setOf(inputName)) {
            "Mô hình phải có đúng một đầu vào '$inputName'."
        }
        require(expectedOutputNames.isNotEmpty() &&
            expectedOutputNames.toSet().size == expectedOutputNames.size) {
            "Danh sách tên đầu ra rỗng hoặc trùng lặp."
        }
        require(session.outputNames.containsAll(expectedOutputNames)) {
            "Thiếu đầu ra ONNX. Có: ${session.outputNames.joinToString()}, cần: ${expectedOutputNames.joinToString()}."
        }
        val expectedElements = shape.fold(1L) { acc, dim ->
            require(dim > 0L) { "Shape đầu vào phải có kích thước dương." }
            Math.multiplyExact(acc, dim)
        }
        require(data.remaining().toLong() == expectedElements) {
            "Số phần tử đầu vào không khớp shape."
        }
        val tensor = ai.onnxruntime.OnnxTensor.createTensor(
            environment, data.duplicate(), shape
        )
        try {
            session.run(mapOf(inputName to tensor)).use { result ->
                val copied = linkedMapOf<String, FloatArray>()
                expectedOutputNames.forEach { name ->
                    val value = result.get(name).orElseThrow {
                        IllegalStateException("Không có tensor đầu ra '$name'.")
                    }
                    val output = value as? ai.onnxruntime.OnnxTensor
                        ?: throw IllegalStateException("Đầu ra '$name' không phải tensor.")
                    val info = output.info as? TensorInfo
                        ?: throw IllegalStateException("Không đọc được metadata đầu ra '$name'.")
                    require(info.type == ai.onnxruntime.OnnxJavaType.FLOAT) {
                        "Đầu ra '$name' phải là FLOAT, nhận ${info.type}."
                    }
                    require(info.shape.isNotEmpty() && info.shape.all { it > 0L }) {
                        "Đầu ra '$name' có shape động hoặc không hợp lệ: ${info.shape.contentToString()}."
                    }
                    val buffer = output.floatBuffer
                        ?: throw IllegalStateException("Không đọc được dữ liệu FLOAT của '$name'.")
                    val values = FloatArray(buffer.remaining())
                    buffer.get(values)
                    val declaredCount = info.shape.fold(1L) { acc, dim ->
                        Math.multiplyExact(acc, dim)
                    }
                    require(values.size.toLong() == declaredCount) {
                        "Kích thước dữ liệu đầu ra '$name' không khớp shape."
                    }
                    copied[name] = values
                }
                return copied
            }
        } finally {
            tensor.close()
        }
    }

    /**
     * Runs a two-input FLOAT graph and copies one runtime-shaped FLOAT output.
     * Unlike runSingleFloatInput, output dimensions may be dynamic in ONNX metadata;
     * the concrete runtime tensor shape is returned and must be validated by caller.
     */
    fun runTwoFloatInputs(
        firstName: String,
        firstData: FloatArray,
        firstShape: LongArray,
        secondName: String,
        secondData: FloatArray,
        secondShape: LongArray,
        outputName: String
    ): Pair<LongArray, FloatArray> {
        check(!closed.get()) { "ONNX session đã đóng." }
        require(session.inputNames == setOf(firstName, secondName)) {
            "Mô hình phải có đúng hai đầu vào '$firstName' và '$secondName'."
        }
        require(session.outputNames == setOf(outputName)) {
            "Mô hình phải có đúng đầu ra '$outputName'."
        }
        fun validate(data: FloatArray, shape: LongArray, name: String) {
            require(shape.isNotEmpty() && shape.all { it > 0L }) { "Shape '$name' không hợp lệ." }
            val count = shape.fold(1L) { acc, dim -> Math.multiplyExact(acc, dim) }
            require(count == data.size.toLong()) { "Dữ liệu '$name' không khớp shape." }
            require(data.all { it.isFinite() }) { "Dữ liệu '$name' có giá trị không hữu hạn." }
        }
        validate(firstData, firstShape, firstName)
        validate(secondData, secondShape, secondName)
        var first: ai.onnxruntime.OnnxTensor? = null
        var second: ai.onnxruntime.OnnxTensor? = null
        try {
            val firstTensor = ai.onnxruntime.OnnxTensor.createTensor(
                environment, FloatBuffer.wrap(firstData), firstShape
            )
            first = firstTensor
            val secondTensor = ai.onnxruntime.OnnxTensor.createTensor(
                environment, FloatBuffer.wrap(secondData), secondShape
            )
            second = secondTensor
            session.run(mapOf(firstName to firstTensor, secondName to secondTensor)).use { result ->
                val value = result.get(outputName).orElseThrow {
                    IllegalStateException("Không có đầu ra '$outputName'.")
                } as? ai.onnxruntime.OnnxTensor
                    ?: throw IllegalStateException("Đầu ra '$outputName' không phải tensor.")
                val info = value.info as? TensorInfo
                    ?: throw IllegalStateException("Không đọc được shape đầu ra '$outputName'.")
                require(info.type == ai.onnxruntime.OnnxJavaType.FLOAT) {
                    "Đầu ra '$outputName' không phải FLOAT."
                }
                val shape = info.shape
                require(shape.isNotEmpty() && shape.all { it > 0L }) {
                    "Shape đầu ra runtime không hợp lệ: ${shape.contentToString()}."
                }
                val buffer = value.floatBuffer
                    ?: throw IllegalStateException("Không đọc được dữ liệu đầu ra '$outputName'.")
                val values = FloatArray(buffer.remaining())
                buffer.get(values)
                val expected = shape.fold(1L) { acc, dim -> Math.multiplyExact(acc, dim) }
                require(values.size.toLong() == expected) {
                    "Số phần tử đầu ra không khớp shape runtime."
                }
                require(values.all { it.isFinite() }) {
                    "Đầu ra '$outputName' chứa giá trị không hữu hạn."
                }
                return shape.copyOf() to values
            }
        } finally {
            second?.close()
            first?.close()
        }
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
