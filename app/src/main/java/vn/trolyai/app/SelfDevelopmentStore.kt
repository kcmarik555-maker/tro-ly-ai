package vn.trolyai.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * On-device learning journal. It stores user feedback and improvement proposals;
 * it never edits executable code or silently changes model weights.
 */
class SelfDevelopmentStore(context: Context) {
    private val stateFile = File(context.filesDir, "self-development/state.json")

    @Synchronized
    fun recordFeedback(helpful: Boolean, answer: String, note: String): String {
        val state = readState()
        val feedback = state.optJSONArray("feedback") ?: JSONArray()
        val cleanNote = note.trim().take(500)
        feedback.put(JSONObject().apply {
            put("id", UUID.randomUUID().toString())
            put("createdAt", System.currentTimeMillis())
            put("helpful", helpful)
            put("answerExcerpt", answer.trim().take(240))
            put("note", cleanNote)
        })
        while (feedback.length() > 100) feedback.remove(0)
        state.put("feedback", feedback)

        if (!helpful) addProposalIfNeeded(state, cleanNote)
        writeState(state)
        return dashboardJson(state)
    }

    @Synchronized
    fun dashboard(): String = dashboardJson(readState())

    @Synchronized
    fun resolveProposal(id: String, accepted: Boolean): String {
        val state = readState()
        val proposals = state.optJSONArray("proposals") ?: JSONArray()
        var found = false
        for (i in 0 until proposals.length()) {
            val item = proposals.optJSONObject(i) ?: continue
            if (item.optString("id") == id) {
                item.put("status", if (accepted) "accepted_for_followup" else "dismissed")
                item.put("updatedAt", System.currentTimeMillis())
                found = true
                break
            }
        }
        if (found) writeState(state)
        return dashboardJson(state)
    }

    @Synchronized
    fun systemGuidance(): String {
        val proposals = readState().optJSONArray("proposals") ?: JSONArray()
        val categories = linkedSetOf<String>()
        for (i in 0 until proposals.length()) {
            val item = proposals.optJSONObject(i) ?: continue
            if (item.optString("status") == "pending") categories.add(item.optString("category"))
        }
        if (categories.isEmpty()) return ""
        val guidance = categories.mapNotNull { category ->
            when (category) {
                "accuracy" -> "Ưu tiên kiểm tra tính chính xác, nêu rõ điều chưa chắc chắn và không suy đoán."
                "style" -> "Điều chỉnh độ dài và cách diễn đạt theo phản hồi; trình bày dễ hiểu, đúng trọng tâm."
                "performance" -> "Trả lời trực tiếp, tránh phần thừa và giữ quy trình xử lý gọn nhẹ."
                "coverage" -> "Kiểm tra xem câu trả lời đã bao quát các khía cạnh quan trọng chưa."
                "review" -> "Tự rà soát câu trả lời trước khi gửi để tránh bỏ sót yêu cầu."
                else -> null
            }
        }
        return if (guidance.isEmpty()) "" else "Các ưu tiên cải thiện rút ra từ phản hồi trước đây:\n- " + guidance.joinToString("\n- ")
    }


    private fun addProposalIfNeeded(state: JSONObject, note: String) {
        val proposals = state.optJSONArray("proposals") ?: JSONArray()
        val category = when {
            note.contains("sai", true) || note.contains("nhầm", true) || note.contains("không đúng", true) -> "accuracy"
            note.contains("dài", true) || note.contains("ngắn", true) || note.contains("dễ hiểu", true) -> "style"
            note.contains("chậm", true) || note.contains("treo", true) || note.contains("lag", true) -> "performance"
            note.contains("thiếu", true) || note.contains("bổ sung", true) -> "coverage"
            else -> "review"
        }
        val duplicate = (0 until proposals.length()).any { i ->
            proposals.optJSONObject(i)?.optString("category") == category &&
                proposals.optJSONObject(i)?.optString("status") == "pending"
        }
        if (duplicate) return

        val title = when (category) {
            "accuracy" -> "Cải thiện độ chính xác và kiểm tra lại thông tin"
            "style" -> "Điều chỉnh độ dài và cách trình bày câu trả lời"
            "performance" -> "Điều tra tốc độ phản hồi và độ ổn định"
            "coverage" -> "Bổ sung kiến thức cho chủ đề còn thiếu"
            else -> "Rà soát câu trả lời bị đánh giá chưa tốt"
        }
        proposals.put(JSONObject().apply {
            put("id", UUID.randomUUID().toString())
            put("createdAt", System.currentTimeMillis())
            put("category", category)
            put("title", title)
            put("detail", note.ifBlank { "Người dùng đánh dấu câu trả lời chưa hữu ích; cần xem lại ngữ cảnh và chất lượng." })
            put("status", "pending")
        })
        while (proposals.length() > 30) proposals.remove(0)
        state.put("proposals", proposals)
    }

    private fun readState(): JSONObject {
        fun parse(file: File): JSONObject? = try {
            if (file.isFile) JSONObject(file.readText(Charsets.UTF_8)) else null
        } catch (_: Exception) {
            null
        }

        val backup = File(stateFile.parentFile, "state.bak")
        val primaryState = parse(stateFile)
        val recovered = if (primaryState != null) {
            primaryState
        } else {
            val backupState = parse(backup)
            if (backupState != null) {
                stateFile.parentFile?.mkdirs()
                val restoreTemp = File(stateFile.parentFile, "state.restore.tmp")
                try {
                    restoreTemp.writeText(backupState.toString(), Charsets.UTF_8)
                    if (restoreTemp.renameTo(stateFile)) backupState else backupState
                } catch (_: Exception) {
                    backupState
                } finally {
                    if (restoreTemp.exists()) restoreTemp.delete()
                }
            } else {
                JSONObject()
            }
        }

        return recovered.apply {
            if (optJSONArray("feedback") == null) put("feedback", JSONArray())
            if (optJSONArray("proposals") == null) put("proposals", JSONArray())
        }
    }

    private fun writeState(state: JSONObject) {
        stateFile.parentFile?.mkdirs()
        val temp = File(stateFile.parentFile, "state.tmp")
        temp.writeText(state.toString(), Charsets.UTF_8)
        val backup = File(stateFile.parentFile, "state.bak")
        if (stateFile.exists()) {
            if (backup.exists()) backup.delete()
            if (!stateFile.renameTo(backup)) throw IllegalStateException("Không thể sao lưu nhật ký tự cải thiện")
        }
        if (!temp.renameTo(stateFile)) {
            if (backup.exists()) backup.renameTo(stateFile)
            throw IllegalStateException("Không thể lưu nhật ký tự cải thiện")
        }
        if (backup.exists()) backup.delete()
    }

    private fun dashboardJson(state: JSONObject): String {
        val feedback = state.optJSONArray("feedback") ?: JSONArray()
        val proposals = state.optJSONArray("proposals") ?: JSONArray()
        var positive = 0
        for (i in 0 until feedback.length()) if (feedback.optJSONObject(i)?.optBoolean("helpful") == true) positive++
        val pending = JSONArray()
        for (i in 0 until proposals.length()) {
            val proposal = proposals.optJSONObject(i) ?: continue
            if (proposal.optString("status") == "pending") pending.put(proposal)
        }
        return JSONObject().apply {
            put("feedbackCount", feedback.length())
            put("positiveCount", positive)
            put("negativeCount", feedback.length() - positive)
            put("pendingCount", pending.length())
            put("proposals", pending)
            put("nextStep", if (pending.length() > 0)
                "Xem các đề xuất, kiểm chứng bằng thử nghiệm rồi mới đưa thay đổi vào phiên bản ứng dụng."
            else "Tiếp tục thu thập phản hồi để nhận diện điểm cần cải thiện.")
        }.toString()
    }
}
