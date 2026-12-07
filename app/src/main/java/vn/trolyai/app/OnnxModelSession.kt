package vn.trolyai.app

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Compares ONNX tensor shapes. A -1 in the expected shape means that
 * dimension is dynamic in the model and is validated by runtime input/output
 * checks instead of being rejected at session initialization.
 */
internal fun onnxExpectedShapeIsValid(expected: LongArray): Boolean =
    expected.isNotEmpty() && expected.all { it > 0L || it == -1L }

internal fun onnxShapeMatches(actual: LongArray, expected: LongArray): Boolean =
    onnxExpectedShapeIsValid(expected) &&
        actual.size == expected.size && expected.indices.all { index ->
            expected[index] == -1L || actual[index] == expected[index]
        }

/**
 * Small reusable ONNX session holder with explicit NNAPI preference and
 * XNNPACK/CPU fallback. A provider label does not prove per-operator GPU/NPU placement.
 * Model-specific preprocessing/postprocessing must be implemented by the caller.
 */
internal class OnnxModelSession(
    modelFile: File,
    intraOpThreads: Int = 2,
    preferNnapi: Boolean = true
) : AutoCloseable {
    private val closed = AtomicBoolean(false)
    private val options: OrtSession.SessionOptions
    private val session: OrtSession
    private val backendDescription: String

    init {
        require(modelFile.isFile && modelFile.canRead() && modelFile.length() > 0L) {
            "Tệp mô hình ONNX không tồn tại hoặc rỗng."
        }
        require(intraOpThreads in 1..4) { "Số luồng CPU phải từ 1 đến 4." }
        var selectedOptions: OrtSession.SessionOptions? = null
        var selectedSession: OrtSession? = null
        var selectedBackend = "CPU"

        // NNAPI can delegate supported graph partitions to the device's GPU/NPU.
        // Unsupported operators remain on ORT CPU kernels. Provider registration
        // or session compilation can fail on a device, so keep a clean CPU fallback.
        if (preferNnapi) {
            val nnapiOptions = OrtSession.SessionOptions()
            try {
                nnapiOptions.setIntraOpNumThreads(intraOpThreads)
                nnapiOptions.addNnapi()
                selectedSession = environment.createSession(modelFile.absolutePath, nnapiOptions)
                selectedOptions = nnapiOptions
                selectedBackend = "NNAPI requested (actual GPU/NPU placement unverified; CPU fallback possible)"
            } catch (_: Exception) {
                runCatching { nnapiOptions.close() }
            }
        }

        // XNNPACK is a useful optimized CPU backend on ARM. Try it when NNAPI
        // cannot initialize; it does not imply GPU/NPU execution.
        if (selectedSession == null) {
            val xnnpackOptions = OrtSession.SessionOptions()
            try {
                xnnpackOptions.setIntraOpNumThreads(intraOpThreads)
                xnnpackOptions.addXnnpack(emptyMap())
                selectedSession = environment.createSession(modelFile.absolutePath, xnnpackOptions)
                selectedOptions = xnnpackOptions
                selectedBackend = "XNNPACK (optimized CPU; graph placement not independently verified)"
            } catch (_: Exception) {
                runCatching { xnnpackOptions.close() }
            }
        }

        if (selectedSession == null) {
            val cpuOptions = OrtSession.SessionOptions()
            try {
                cpuOptions.setIntraOpNumThreads(intraOpThreads)
                selectedSession = environment.createSession(modelFile.absolutePath, cpuOptions)
                selectedOptions = cpuOptions
                selectedBackend = "CPU"
            } catch (e: Exception) {
                runCatching { cpuOptions.close() }
                throw IllegalStateException("Không mở được mô hình ONNX bằng NNAPI, XNNPACK hoặc CPU: ${e.message}", e)
            }
        }

        options = checkNotNull(selectedOptions)
        session = checkNotNull(selectedSession)
        backendDescription = selectedBackend
    }

    /** Provider preference used to create this session; does not prove GPU/NPU placement. */
    fun executionBackendDescription(): String = backendDescription

    fun inputNames(): Set<String> {
        check(!closed.get()) { "ONNX session đã đóng." }
        return session.inputNames.toSet()
    }

    fun outputNames(): Set<String> {
        check(!closed.get()) { "ONNX session đã đóng." }
        return session.outputNames.toSet()
    }

    /**
     * Fails during model initialization when a named graph tensor does not
     * match the model-specific FLOAT shape contract expected by its adapter.
     * This prevents a successful session open from being mistaken for a
     * compatible model.
     */
    fun requireFloatTensorContract(
        name: String,
        expectedShape: LongArray,
        input: Boolean
    ) {
        check(!closed.get()) { "ONNX session đã đóng." }
        require(onnxExpectedShapeIsValid(expectedShape)) {
            "Tensor contract phải có shape tĩnh dương."
        }
        val nodes = if (input) session.inputInfo else session.outputInfo
        val node = nodes[name]
            ?: throw IllegalArgumentException("Không tìm thấy tensor ONNX '$name'.")
        val info = node.info as? TensorInfo
            ?: throw IllegalArgumentException("Tensor '$name' không phải tensor ONNX.")
        require(info.type == ai.onnxruntime.OnnxJavaType.FLOAT) {
            "Tensor '$name' phải là FLOAT, nhận được ${info.type}."
        }
        require(onnxShapeMatches(info.shape, expectedShape)) {
            "Tensor '$name' sai shape: cần ${expectedShape.contentToString()} " +
                "(-1 = chiều động), nhận ${info.shape.contentToString()}."
        }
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
        val executionBackend: String,
        val medianMillis: Double,
        val p95Millis: Double,
        val inputDescription: String,
        val outputNames: List<String>
    ) {
        fun toPlainText(): String = buildString {
            appendLine("ONNX smoke benchmark (zero inputs; not a task-quality test)")
            appendLine("Session provider: $executionBackend")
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
                executionBackend = backendDescription,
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
     * Runs a graph with multiple named FLOAT inputs and copies named FLOAT
     * outputs before closing the native result. Input order is irrelevant:
     * every tensor is associated with its explicit ONNX input name.
     */
    fun runNamedFloatInputs(
        inputs: Map<String, Pair<FloatBuffer, LongArray>>,
        expectedOutputNames: List<String>
    ): Map<String, FloatArray> {
        check(!closed.get()) { "ONNX session đã đóng." }
        require(inputs.isNotEmpty()) { "Không có tensor đầu vào." }
        require(inputs.keys == session.inputNames) {
            "Tên tensor đầu vào không khớp mô hình. Cần: ${session.inputNames.joinToString()}, nhận: ${inputs.keys.joinToString()}."
        }
        require(expectedOutputNames.isNotEmpty() &&
            expectedOutputNames.toSet().size == expectedOutputNames.size) {
            "Danh sách tên đầu ra rỗng hoặc trùng lặp."
        }
        require(session.outputNames.containsAll(expectedOutputNames)) {
            "Thiếu đầu ra ONNX. Có: ${session.outputNames.joinToString()}, cần: ${expectedOutputNames.joinToString()}."
        }
        val tensors = linkedMapOf<String, ai.onnxruntime.OnnxTensor>()
        try {
            inputs.forEach { (name, input) ->
                val (buffer, shape) = input
                require(shape.isNotEmpty() && shape.all { it > 0L }) {
                    "Shape đầu vào '$name' phải có kích thước dương."
                }
                val count = shape.fold(1L) { acc, dim -> Math.multiplyExact(acc, dim) }
                require(buffer.remaining().toLong() == count) {
                    "Số phần tử đầu vào '$name' không khớp shape."
                }
                tensors[name] = ai.onnxruntime.OnnxTensor.createTensor(
                    environment, buffer.duplicate(), shape
                )
            }
            session.run(tensors).use { result ->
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
                    val count = info.shape.fold(1L) { acc, dim -> Math.multiplyExact(acc, dim) }
                    require(values.size.toLong() == count) {
                        "Kích thước dữ liệu đầu ra '$name' không khớp shape."
                    }
                    require(values.all { it.isFinite() }) {
                        "Đầu ra '$name' chứa giá trị không hữu hạn."
                    }
                    copied[name] = values
                }
                return copied
            }
        } finally {
            tensors.values.forEach { runCatching { it.close() } }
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
