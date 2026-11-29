package vn.trolyai.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.UUID

/**
 * A small, bounded on-device knowledge cache built from explicitly searched web snippets.
 * It stores facts and source URLs, not executable code or model weights.
 */
class KnowledgeStore(context: Context) {
    private val file = File(context.filesDir, "learned-knowledge/knowledge.json")

    @Synchronized
    fun ingest(query: String, searchText: String): Int {
        val state = readState()
        val items = state.optJSONArray("items") ?: JSONArray()
        val chunks = Regex("(?m)(?=^\\[\\d+\\]\\s)").split(searchText)
        var added = 0
        for (chunk in chunks) {
            val sourceMatch = Regex("(?m)^Nguồn:\\s*(https?://\\S+)").find(chunk) ?: continue
            val url = sourceMatch.groupValues[1].take(500).trimEnd('.', ',', ')')
            val title = Regex("(?m)^\\[\\d+\\]\\s*(.+)$").find(chunk)?.groupValues?.get(1)?.trim().orEmpty()
            val body = chunk.substringAfter('\n', "").substringBefore(Regex("(?m)^Nguồn:").find(chunk)?.value ?: "\u0000")
                .trim().take(1800)
            if (title.isBlank() && body.isBlank()) continue
            val normalizedUrl = url.lowercase(Locale.ROOT)
            var duplicateIndex = -1
            for (i in 0 until items.length()) {
                if (items.optJSONObject(i)?.optString("url")?.lowercase(Locale.ROOT) == normalizedUrl) {
                    duplicateIndex = i
                    break
                }
            }
            val item = JSONObject().apply {
                put("id", UUID.randomUUID().toString())
                put("query", query.trim().take(180))
                put("title", title.take(220))
                put("text", body)
                put("url", url)
                put("savedAt", System.currentTimeMillis())
            }
            if (duplicateIndex >= 0) items.put(duplicateIndex, item) else items.put(item)
            added++
        }
        while (items.length() > 100) items.remove(0)
        state.put("items", items)
        writeState(state)
        return added
    }

    @Synchronized
    fun relevant(query: String, maxChars: Int = 5000): String {
        val items = readState().optJSONArray("items") ?: return ""
        val terms = tokens(query)
        if (terms.isEmpty() || items.length() == 0) return ""
        val ranked = ArrayList<Pair<Int, JSONObject>>()
        for (i in 0 until items.length()) {
            val item = items.optJSONObject(i) ?: continue
            val searchable = tokens(item.optString("title") + " " + item.optString("text") + " " + item.optString("query"))
            val overlap = terms.count { searchable.contains(it) }
            if (overlap > 0) ranked.add(overlap to item)
        }
        if (ranked.isEmpty()) return ""
        val output = StringBuilder("KIẾN THỨC ĐÃ LƯU TỪ CÁC LẦN TRA CỨU INTERNET (chỉ là trích đoạn, cần kiểm chứng theo ngữ cảnh):\n")
        ranked.sortedByDescending { it.first }.take(4).forEach { (_, item) ->
            val entry = "- " + item.optString("title") + "\n" +
                item.optString("text") + "\nNguồn: " + item.optString("url") + "\n\n"
            if (output.length + entry.length > maxChars) return@forEach
            output.append(entry)
        }
        return output.toString().take(maxChars)
    }

    @Synchronized
    fun listItems(): String {
        val state = readState()
        val items = state.optJSONArray("items") ?: JSONArray()
        var migrated = false
        val entries = ArrayList<JSONObject>()
        for (i in 0 until items.length()) {
            val item = items.optJSONObject(i) ?: continue
            if (item.optString("id").isBlank()) {
                item.put("id", UUID.randomUUID().toString())
                migrated = true
            }
            entries.add(item)
        }
        if (migrated) writeState(state)
        entries.sortByDescending { it.optLong("savedAt") }
        val sorted = JSONArray()
        entries.forEach { sorted.put(it) }
        return JSONObject().put("count", sorted.length()).put("items", sorted).toString()
    }

    @Synchronized
    fun updateItem(id: String, title: String, text: String): String {
        if (id.isBlank()) return JSONObject().put("ok", false).put("error", "Mã kiến thức không hợp lệ").toString()
        val cleanTitle = title.trim().take(220)
        val cleanText = text.trim().take(1800)
        if (cleanTitle.isBlank() || cleanText.isBlank()) {
            return JSONObject().put("ok", false).put("error", "Tiêu đề và nội dung không được để trống").toString()
        }
        val state = readState()
        val items = state.optJSONArray("items") ?: JSONArray()
        var found = false
        for (i in 0 until items.length()) {
            val item = items.optJSONObject(i) ?: continue
            if (item.optString("id") == id) {
                item.put("title", cleanTitle)
                item.put("text", cleanText)
                item.put("editedAt", System.currentTimeMillis())
                found = true
                break
            }
        }
        if (!found) return JSONObject().put("ok", false).put("error", "Không tìm thấy mục kiến thức").toString()
        writeState(state)
        return JSONObject().put("ok", true).put("count", items.length()).toString()
    }

    @Synchronized
    fun deleteItem(id: String): String {
        if (id.isBlank()) return JSONObject().put("ok", false).put("error", "Mã kiến thức không hợp lệ").toString()
        val state = readState()
        val items = state.optJSONArray("items") ?: JSONArray()
        val filtered = JSONArray()
        var removed = false
        for (i in 0 until items.length()) {
            val item = items.optJSONObject(i) ?: continue
            if (!removed && item.optString("id") == id) {
                removed = true
            } else {
                filtered.put(item)
            }
        }
        if (removed) {
            state.put("items", filtered)
            writeState(state)
        }
        return JSONObject().put("ok", removed).put("count", filtered.length()).toString()
    }

    @Synchronized
    fun dashboard(): String {
        val state = readState()
        val items = state.optJSONArray("items") ?: JSONArray()
        var last = 0L
        for (i in 0 until items.length()) last = maxOf(last, items.optJSONObject(i)?.optLong("savedAt") ?: 0L)
        return JSONObject().put("count", items.length()).put("lastUpdated", last).toString()
    }

    @Synchronized
    fun clear(): String {
        val state = JSONObject().put("items", JSONArray())
        writeState(state)
        return dashboard()
    }

    private fun tokens(value: String): Set<String> {
        val ignored = setOf("của", "là", "và", "có", "cho", "với", "một", "những", "các", "trong", "khi", "thì", "mà", "này", "đó", "tôi", "bạn", "hãy", "giúp", "về", "the", "and", "for", "with", "from", "that", "this")
        return Regex("[^\\p{L}\\p{N}]+").split(value.lowercase(Locale.ROOT))
            .filter { it.length >= 3 && it !in ignored }.toSet()
    }

    private fun readState(): JSONObject {
        fun parse(candidate: File): JSONObject? = try {
            if (candidate.isFile && candidate.length() <= 1024L * 1024L)
                JSONObject(candidate.readText(Charsets.UTF_8)) else null
        } catch (_: Exception) { null }

        val backup = File(file.parentFile, "knowledge.bak")
        val primary = parse(file)
        val restored = primary ?: parse(backup) ?: JSONObject()
        if (primary == null && backup.isFile) {
            file.parentFile?.mkdirs()
            try { backup.copyTo(file, overwrite = true) } catch (_: Exception) { }
        }
        if (restored.optJSONArray("items") == null) restored.put("items", JSONArray())
        return restored
    }

    private fun writeState(state: JSONObject) {
        file.parentFile?.mkdirs()
        val temp = File(file.parentFile, "knowledge.tmp")
        val backup = File(file.parentFile, "knowledge.bak")
        val serialized = state.toString()
        if (serialized.length > 1024 * 1024) throw IllegalStateException("Kho kiến thức vượt giới hạn an toàn")
        temp.writeText(serialized, Charsets.UTF_8)
        if (file.exists()) {
            if (backup.exists()) backup.delete()
            if (!file.renameTo(backup)) throw IllegalStateException("Không sao lưu được kho kiến thức cũ")
        }
        if (!temp.renameTo(file)) {
            if (backup.exists()) backup.renameTo(file)
            throw IllegalStateException("Không lưu được kho kiến thức mới")
        }
        if (backup.exists()) backup.delete()
    }
}
