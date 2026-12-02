package vn.trolyai.app

/**
 * Stable, UI-independent selection state for multi-face images.
 *
 * Detection order is normalized by reading order (top-to-bottom, then
 * left-to-right) so labels remain intuitive. The selected item is identified
 * by its current index in this immutable snapshot; callers must clear/rebuild
 * selection whenever a new detection snapshot is installed.
 */
internal class FaceSelectionModel {
    data class Candidate(
        val id: Int,
        val box: FloatArray,
        val score: Float,
        val landmarks: List<ScrfdDecoder.Point>
    ) {
        init {
            require(box.size == 4)
            require(box.all { it.isFinite() })
            require(box[2] > box[0] && box[3] > box[1])
            require(score.isFinite() && score in 0f..1f)
            require(landmarks.size == 5)
        }

        val centerX: Float get() = (box[0] + box[2]) / 2f
        val centerY: Float get() = (box[1] + box[3]) / 2f
    }

    data class Snapshot(
        val faces: List<Candidate>,
        val selectedId: Int?
    ) {
        val selected: Candidate? get() = faces.firstOrNull { it.id == selectedId }
    }

    private var snapshot = Snapshot(emptyList(), null)

    @Synchronized
    fun update(detections: List<ScrfdDecoder.Detection>): Snapshot {
        val ordered = detections
            .filter { it.box.size == 4 && it.box.all(Float::isFinite) &&
                it.box[2] > it.box[0] && it.box[3] > it.box[1] &&
                it.score.isFinite() && it.score in 0f..1f && it.landmarks.size == 5 }
            .sortedWith(compareBy<ScrfdDecoder.Detection> { (it.box[1] + it.box[3]) / 2f }
                .thenBy { (it.box[0] + it.box[2]) / 2f })
            .mapIndexed { index, detection ->
                Candidate(index + 1, detection.box.copyOf(), detection.score, detection.landmarks.toList())
            }
        snapshot = Snapshot(ordered, null)
        return snapshot
    }

    @Synchronized
    fun select(id: Int): Snapshot {
        require(snapshot.faces.any { it.id == id }) { "Không tìm thấy khuôn mặt được chọn." }
        snapshot = snapshot.copy(selectedId = id)
        return snapshot
    }

    @Synchronized
    fun clearSelection(): Snapshot {
        snapshot = snapshot.copy(selectedId = null)
        return snapshot
    }

    @Synchronized
    fun current(): Snapshot = snapshot
}
