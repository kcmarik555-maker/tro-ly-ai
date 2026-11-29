package vn.assistant.ai

import android.app.Activity
import android.os.Bundle
import android.content.Intent
import android.net.Uri
import android.widget.*
import android.view.ViewGroup
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val busy = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)
    private val nativeControlLock = Any()
    private val timedOut = AtomicBoolean(false)
    private val watchdog = Executors.newSingleThreadScheduledExecutor()
    private val requestCounter = AtomicLong(0)
    private var modelPath: String? = null
    private val conversation = mutableListOf<Pair<String, String>>()
    private val prefs by lazy { getSharedPreferences("assistant_local", MODE_PRIVATE) }
    private var timeoutTask: ScheduledFuture<*>? = null
    private lateinit var status: TextView
    private lateinit var transcript: TextView
    private lateinit var prompt: EditText
    private lateinit var send: Button
    private lateinit var choose: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 24)
        }
        val title = TextView(this).apply { text = "Trợ lý AI · Offline"; textSize = 24f }
        status = TextView(this).apply { text = "Chưa chọn mô hình GGUF" }
        choose = Button(this).apply {
            text = "Chọn mô hình GGUF"
            isEnabled = true
            setOnClickListener {
                status.text = "Đang mở trình chọn tệp…"
                runCatching { chooseModel() }
                    .onFailure { status.text = "Không mở được trình chọn tệp: ${it.message}" }
            }
        }
        transcript = TextView(this).apply {
            text = "Xin chào! Hãy chọn mô hình GGUF để bắt đầu trò chuyện offline.\n"
            textSize = 16f
        }
        val scroll = ScrollView(this).apply { addView(transcript) }
        prompt = EditText(this).apply { hint = "Nhập câu hỏi…"; minLines = 2 }
        send = Button(this).apply {
            text = "Gửi"
            isEnabled = true
            setOnClickListener {
                status.text = "Đã nhận thao tác Gửi"
                submit()
            }
        }
        val stop = Button(this).apply {
            text = "Dừng"
            isEnabled = true
            setOnClickListener {
                stopRequested.set(true)
                status.text = "Đã nhận lệnh dừng"
                runCatching { NativeEngine.stop() }
                    .onFailure { status.text = "Lệnh dừng: ${it.message}" }
            }
        }
        root.addView(title)
        root.addView(status)
        root.addView(choose)
        root.addView(scroll, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
        root.addView(prompt)
        root.addView(LinearLayout(this).apply {
            addView(send, LinearLayout.LayoutParams(0, -2, 1f))
            addView(stop, LinearLayout.LayoutParams(0, -2, 1f))
        })
        setContentView(root)
        restoreConversation()
        // Defer loading a previously selected multi-GB model until explicitly requested.
        choose.isEnabled = true
        send.isEnabled = true
        status.text = "Sẵn sàng. Chọn tệp GGUF để bắt đầu."
    }

    private fun restoreSavedModel() {
        val savedPath = prefs.getString("model_path", null) ?: return
        val file = File(savedPath)
        if (!file.isFile || file.length() == 0L) {
            prefs.edit().remove("model_path").apply()
            return
        }
        if (!busy.compareAndSet(false, true)) return
        choose.isEnabled = false
        send.isEnabled = false
        status.text = "Đang nạp lại mô hình đã chọn…"
        worker.execute {
            val result = runCatching {
                val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                NativeEngine.loadModel(file.absolutePath, 4096, threads)
            }.getOrElse { "Lỗi nạp lại mô hình: ${it.message}" }
            runOnUiThread {
                if (result.startsWith("Đã nạp")) modelPath = file.absolutePath
                else {
                    modelPath = null
                    prefs.edit().remove("model_path").apply()
                }
                status.text = result
                send.isEnabled = modelPath != null
                choose.isEnabled = true
                busy.set(false)
            }
        }
    }

    private fun chooseModel() {
        if (busy.get()) {
            status.text = "Hãy đợi tác vụ hiện tại kết thúc trước"
            return
        }
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "application/octet-stream"
        }
        startActivityForResult(intent, 100)
    }

    @Deprecated("Legacy result API kept for broad device compatibility")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != 100 || resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: return
        if (!busy.compareAndSet(false, true)) return
        choose.isEnabled = false
        send.isEnabled = false
        status.text = "Đang sao chép và nạp mô hình…"
        modelPath = null
        worker.execute {
            val result = runCatching {
                val target = File(filesDir, "model.gguf")
                val temp = File(filesDir, "model.gguf.part")
                contentResolver.openInputStream(uri)?.use { input ->
                    temp.outputStream().buffered().use { output ->
                        val buffer = ByteArray(1024 * 1024)
                        while (true) {
                            val count = input.read(buffer)
                            if (count < 0) break
                            output.write(buffer, 0, count)
                        }
                    }
                } ?: error("Không đọc được tệp mô hình")
                if (temp.length() == 0L) error("Tệp mô hình rỗng")
                if (target.exists() && !target.delete()) error("Không thay thế được mô hình cũ")
                if (!temp.renameTo(target)) error("Không hoàn tất sao chép mô hình")
                val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                NativeEngine.loadModel(target.absolutePath, 4096, threads)
            }.getOrElse { "Lỗi nạp mô hình: ${it.message}" }
            runOnUiThread {
                if (result.startsWith("Đã nạp")) {
                    modelPath = File(filesDir, "model.gguf").absolutePath
                    prefs.edit().putString("model_path", modelPath).apply()
                } else {
                    modelPath = null
                    prefs.edit().remove("model_path").apply()
                }
                status.text = result
                if (modelPath == null) status.text = "$result\nHãy chọn lại mô hình hợp lệ trước khi chat."
                choose.isEnabled = true
                send.isEnabled = modelPath != null
                busy.set(false)
            }
        }
    }

    private fun submit() {
        val question = prompt.text.toString().trim()
        if (question.isEmpty()) {
            status.text = "Hãy nhập câu hỏi trước khi nhấn Gửi"
            return
        }
        if (modelPath == null) {
            status.text = "Bạn cần chọn mô hình GGUF trước"
            return
        }
        if (!busy.compareAndSet(false, true)) return
        transcript.append("\nBạn: $question\nAI: Đang suy nghĩ…\n")
        prompt.setText("")
        send.isEnabled = false
        choose.isEnabled = false
        status.text = "Đang suy luận offline…"
        val promptWithContext = buildString {
            append("Hãy trả lời bằng tiếng Việt rõ ràng và hữu ích.\n")
            conversation.takeLast(6).forEach { (user, assistant) ->
                append("Người dùng: ").append(user).append("\nTrợ lý: ").append(assistant).append("\n")
            }
            append("Người dùng: ").append(question).append("\nTrợ lý:")
        }
        val requestId = requestCounter.incrementAndGet()
        stopRequested.set(false)
        timedOut.set(false)
        timeoutTask?.cancel(false)
        timeoutTask = watchdog.schedule({
            if (requestCounter.get() == requestId && busy.get()) {
                timedOut.set(true)
                stopRequested.set(true)
                synchronized(nativeControlLock) { NativeEngine.stop() }
                runOnUiThread {
                    if (requestCounter.get() == requestId) {
                        transcript.append("\n[Quá 120 giây. Đã yêu cầu dừng; chờ lõi AI kết thúc an toàn.]\n")
                        status.text = "Đang chờ lõi AI dừng…"
                        send.isEnabled = false
                        choose.isEnabled = false
                    }
                }
            }
        }, 120, TimeUnit.SECONDS)

        worker.submit {
            val answer = try {
                val mayStart = synchronized(nativeControlLock) {
                    if (stopRequested.get()) false
                    else {
                        NativeEngine.beginGeneration()
                        true
                    }
                }
                if (!mayStart) "[Đã dừng trước khi bắt đầu]"
                else NativeEngine.generate(promptWithContext, 384, 0.7f)
            } catch (error: Throwable) {
                "Không thể tạo câu trả lời: ${error.message}"
            }
            runOnUiThread {
                if (requestCounter.get() == requestId && busy.compareAndSet(true, false)) {
                    timeoutTask?.cancel(false)
                    val didTimeout = timedOut.getAndSet(false)
                    if (!didTimeout && !stopRequested.get()) {
                        transcript.append("$answer\n")
                        conversation.add(question to answer)
                        if (conversation.size > 30) conversation.removeAt(0)
                        persistConversation()
                        status.text = "Sẵn sàng"
                    } else {
                        transcript.append("\n[Đã kết thúc lượt suy luận; câu trả lời chưa được lưu.]\n")
                        status.text = "Đã dừng. Có thể gửi câu hỏi mới."
                    }
                    send.isEnabled = modelPath != null
                    choose.isEnabled = true
                }
            }
        }
    }

    private fun restoreConversation() {
        val saved = prefs.getString("history", null) ?: return
        runCatching {
            val rows = org.json.JSONArray(saved)
            for (index in 0 until rows.length()) {
                val row = rows.getJSONObject(index)
                val user = row.optString("user")
                val assistant = row.optString("assistant")
                if (user.isNotBlank()) {
                    conversation.add(user to assistant)
                    transcript.append("\nBạn: $user\nAI: $assistant\n")
                }
            }
        }.onFailure { prefs.edit().remove("history").apply() }
    }

    private fun persistConversation() {
        val rows = org.json.JSONArray()
        conversation.forEach { (user, assistant) ->
            rows.put(org.json.JSONObject().put("user", user).put("assistant", assistant))
        }
        prefs.edit().putString("history", rows.toString()).apply()
    }

    override fun onDestroy() {
        NativeEngine.stop()
        timeoutTask?.cancel(false)
        watchdog.shutdownNow()
        // Queue teardown behind any active inference; never wait for native on UI thread.
        worker.execute { runCatching { NativeEngine.unload() } }
        worker.shutdown()
        super.onDestroy()
    }
}
