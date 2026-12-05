package vn.trolyai.app

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.util.UUID

/**
 * Bounded private-cache importer for a user-selected MP4 Face Swap source.
 * It validates media tracks and prepares the source/video inputs for the
 * AlphaFace frame-processing and hardware encoding pipeline.
 */
internal class FaceSwapVideoImporter(context: Context) {
    private val appContext = context.applicationContext
    private val resolver = appContext.contentResolver

    companion object {
        const val MAX_VIDEO_BYTES = 500L * 1024L * 1024L
        const val MAX_DURATION_MS = 10L * 60L * 1000L
        const val MAX_WIDTH = 3840
        const val MAX_HEIGHT = 2160
        private const val BUFFER_SIZE = 128 * 1024
    }

    private data class ProbedMetadata(
        val durationMs: Long,
        val width: Int,
        val height: Int,
        val rotationDegrees: Int
    )

    data class Request(
        val sourceFaceImagePath: String,
        val targetVideoPath: String,
        val mode: FaceSwapSession.Mode,
        val durationMs: Long,
        val width: Int,
        val height: Int,
        val rotationDegrees: Int,
        val frameRate: Int?,
        val videoMime: String,
        val audioMime: String?,
        val audioTrackIndex: Int?,
        val audioSampleRate: Int?,
        val audioChannelCount: Int?,
        val audioProfile: Int?,
        val audioPassthroughCandidate: Boolean
    )

    @Throws(IOException::class, SecurityException::class)
    fun importSession(sourceFaceImagePath: String, videoUri: Uri, mode: FaceSwapSession.Mode): Request {
        val source = File(sourceFaceImagePath)
        if (!source.isFile || !source.canRead() || source.length() <= 0L) {
            throw IOException("Ảnh khuôn mặt nguồn không còn hợp lệ.")
        }
        val directory = File(appContext.cacheDir, "face_swap/videos")
        if (!directory.exists() && !directory.mkdirs()) {
            throw IOException("Không tạo được vùng lưu video riêng tư.")
        }
        val destination = File(directory, "${UUID.randomUUID()}.mp4")
        var total = 0L
        try {
            val input = resolver.openInputStream(videoUri) ?: throw IOException("Không mở được video.")
            input.use { stream ->
                FileOutputStream(destination).use { output ->
                    val buffer = ByteArray(BUFFER_SIZE)
                    while (true) {
                        val count = stream.read(buffer)
                        if (count < 0) break
                        total += count
                        if (total > MAX_VIDEO_BYTES) throw IOException("Video vượt giới hạn 500 MB.")
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                }
            }
            if (total == 0L) throw IOException("Video rỗng.")
            if (!hasMp4FileTypeBox(destination)) {
                throw IOException("Tệp được chọn không có chữ ký container MP4 hợp lệ.")
            }

            val retriever = MediaMetadataRetriever()
            val metadata = try {
                retriever.setDataSource(destination.absolutePath)
                val duration = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: throw IOException("Không đọc được thời lượng video.")
                val width = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                    ?.toIntOrNull() ?: throw IOException("Không đọc được chiều rộng video.")
                val height = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                    ?.toIntOrNull() ?: throw IOException("Không đọc được chiều cao video.")
                val rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
                    ?.toIntOrNull()?.let { ((it % 360) + 360) % 360 } ?: 0
                ProbedMetadata(duration, width, height, rotation)
            } finally {
                retriever.release()
            }
            val duration = metadata.durationMs
            val width = metadata.width
            val height = metadata.height
            val rotation = metadata.rotationDegrees

            // Probe actual tracks rather than trusting only the provider MIME label.
            val extractor = MediaExtractor()
            val tracks = try {
                extractor.setDataSource(destination.absolutePath)
                val trackCount = extractor.trackCount
                // Track metadata is supplied by the input container. Bound
                // enumeration work before allocating a list for every track.
                if (trackCount !in 1..32) {
                    throw IOException("Video có số lượng track không hợp lệ hoặc vượt giới hạn hỗ trợ.")
                }
                (0 until trackCount).map { index ->
                    val format = extractor.getTrackFormat(index)
                    val mimeType = format.getString(MediaFormat.KEY_MIME)
                        ?: throw IOException("Không xác định được codec của track media.")
                    Triple(index, mimeType, format)
                }
            } finally {
                extractor.release()
            }
            val videoTracks = tracks.filter { it.second.startsWith("video/") }
            if (videoTracks.isEmpty()) {
                throw IOException("Tệp MP4 không có track video.")
            }
            // The current decoder selects one video stream only. Refuse
            // ambiguous multi-video containers rather than silently choosing
            // one angle, thumbnail stream, or alternate presentation.
            if (videoTracks.size > 1) {
                throw IOException(
                    "Video có nhiều track hình ảnh; hiện chưa hỗ trợ chọn luồng video."
                )
            }
            val videoTrack = videoTracks.single()
            val videoFormat = videoTrack.third
            val codedWidth = videoFormat.takeIf { it.containsKey(MediaFormat.KEY_WIDTH) }
                ?.getInteger(MediaFormat.KEY_WIDTH) ?: 0
            val codedHeight = videoFormat.takeIf { it.containsKey(MediaFormat.KEY_HEIGHT) }
                ?.getInteger(MediaFormat.KEY_HEIGHT) ?: 0
            // Coded orientation may be portrait and then rotated by metadata.
            // Bound each coded axis by the larger display limit; validate the
            // oriented dimensions against MAX_WIDTH x MAX_HEIGHT below.
            if (codedWidth <= 0 || codedHeight <= 0 ||
                codedWidth > MAX_WIDTH || codedHeight > MAX_WIDTH
            ) {
                throw IOException("Kích thước khung hình gốc của track video không hợp lệ hoặc vượt giới hạn 4K.")
            }
            // The retriever and extractor inspect different layers of the container.
            // Reject inconsistent dimensions instead of letting decoder allocation
            // discover the mismatch after codec resources have been created.
            if (codedWidth != width || codedHeight != height) {
                throw IOException("Thông tin độ phân giải video không nhất quán giữa metadata và track.")
            }
            // The pipeline only understands video and audio streams. Reject
            // every other track MIME (including timed text, captions, and
            // container-specific metadata) instead of silently dropping it.
            val unsupportedTrack = tracks.firstOrNull {
                !it.second.startsWith("video/") && !it.second.startsWith("audio/")
            }
            if (unsupportedTrack != null) {
                throw IOException(
                    "Video có track phụ (" + unsupportedTrack.second +
                        "); hiện chưa hỗ trợ giữ track này."
                )
            }
            val audioTracks = tracks.filter { it.second.startsWith("audio/") }
            // The current export pipeline can preserve exactly one source audio
            // track. Choosing the first track implicitly could discard alternate
            // language, commentary, or descriptive-audio tracks without consent.
            if (audioTracks.size > 1) {
                throw IOException(
                    "Video có nhiều track âm thanh; hiện chưa hỗ trợ chọn và giữ riêng từng track."
                )
            }
            val audioTrack = audioTracks.firstOrNull()
            val frameRate = videoFormat.takeIf { it.containsKey(MediaFormat.KEY_FRAME_RATE) }
                ?.getInteger(MediaFormat.KEY_FRAME_RATE)
                ?.takeIf { it in 1..60 }
            // The streaming decoder has a hard 18,000-frame safety cap.
            // Reject a declared duration/rate combination that is already
            // guaranteed to exceed it, instead of importing successfully and
            // failing only after minutes of AI inference. Variable-frame-rate
            // sources are still guarded by the decoder's actual frame counter.
            if (frameRate != null) {
                val estimatedFrames = try {
                    val frameProduct = Math.multiplyExact(duration, frameRate.toLong())
                    // Round up: floor division can miss one frame near the
                    // 18,000-frame boundary and defer rejection until inference.
                    frameProduct / 1_000L + if (frameProduct % 1_000L == 0L) 0L else 1L
                } catch (_: ArithmeticException) {
                    throw IOException("Số khung hình ước tính của video vượt giới hạn.")
                }
                if (estimatedFrames > 18_000L) {
                    throw IOException(
                        "Video vượt giới hạn 18.000 khung hình ở tốc độ $frameRate fps; " +
                            "hãy chọn video ngắn hơn."
                    )
                }
            }
            val audioFormat = audioTrack?.third
            val audioSampleRate = audioFormat
                ?.takeIf { it.containsKey(MediaFormat.KEY_SAMPLE_RATE) }
                ?.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                ?.takeIf { it in 8_000..192_000 }
            val audioChannelCount = audioFormat
                ?.takeIf { it.containsKey(MediaFormat.KEY_CHANNEL_COUNT) }
                ?.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                ?.takeIf { it in 1..8 }
            val audioProfile = audioFormat
                ?.takeIf { it.containsKey(MediaFormat.KEY_AAC_PROFILE) }
                ?.getInteger(MediaFormat.KEY_AAC_PROFILE)
            val audioCodecConfigPresent = audioFormat?.let { format ->
                try {
                    format.getByteBuffer("csd-0")?.remaining()?.let { it > 0 } == true
                } catch (_: RuntimeException) {
                    false
                }
            } ?: false
            // Limit initial passthrough eligibility to common AAC profiles
            // represented in MP4. Missing/unknown profiles remain ineligible.
            val supportedAacProfiles = setOf(
                MediaCodecInfo.CodecProfileLevel.AACObjectLC,
                MediaCodecInfo.CodecProfileLevel.AACObjectHE,
                MediaCodecInfo.CodecProfileLevel.AACObjectHE_PS
            )
            val audioPassthroughCandidate =
                audioTrack?.second == MediaFormat.MIMETYPE_AUDIO_AAC &&
                    audioSampleRate != null && audioChannelCount != null &&
                    audioProfile in supportedAacProfiles && audioCodecConfigPresent
            if (duration <= 0L || duration > MAX_DURATION_MS) {
                throw IOException("Video phải dài từ 1 ms đến tối đa 10 phút.")
            }
            if (rotation !in setOf(0, 90, 180, 270)) {
                throw IOException("Video có thông tin xoay không hợp lệ.")
            }
            // Rotation changes display orientation, not the coded frame dimensions.
            val displayWidth = if (rotation == 90 || rotation == 270) height else width
            val displayHeight = if (rotation == 90 || rotation == 270) width else height
            if (displayWidth <= 0 || displayHeight <= 0 ||
                displayWidth > MAX_WIDTH || displayHeight > MAX_HEIGHT
            ) {
                throw IOException("Độ phân giải hiển thị video vượt giới hạn 4K.")
            }
            return Request(
                sourceFaceImagePath = source.absolutePath,
                targetVideoPath = destination.absolutePath,
                mode = mode,
                durationMs = duration,
                width = width,
                height = height,
                rotationDegrees = rotation,
                frameRate = frameRate,
                videoMime = videoTrack.second,
                audioMime = audioTrack?.second,
                audioTrackIndex = audioTrack?.first,
                audioSampleRate = audioSampleRate,
                audioChannelCount = audioChannelCount,
                audioProfile = audioProfile,
                audioPassthroughCandidate = audioPassthroughCandidate
            )
        } catch (failure: Exception) {
            // Preserve the original failure while recording an unsuccessful
            // cleanup so a temporary private-cache file is not silently hidden.
            if (destination.exists() && !destination.delete()) {
                failure.addSuppressed(IOException("Không xóa được video tạm sau khi import thất bại."))
            }
            throw failure
        }
    }

    /** Provider MIME labels are inconsistent, so verify the ISO-BMFF ftyp box. */
    private fun hasMp4FileTypeBox(file: File): Boolean {
        if (file.length() < 12L) return false
        return RandomAccessFile(file, "r").use { input ->
            input.seek(4L)
            val boxType = ByteArray(4)
            input.readFully(boxType)
            boxType.contentEquals(byteArrayOf(102, 116, 121, 112))
        }
    }

    @Throws(IOException::class)
    fun clearImportedVideos() {
        val directory = File(appContext.cacheDir, "face_swap/videos")
        if (!directory.exists()) return
        if (!directory.isDirectory) {
            throw IOException("Đường dẫn cache video không phải thư mục.")
        }
        val entries = directory.listFiles()
            ?: throw IOException("Không thể liệt kê video trong cache để dọn dẹp.")
        val unexpected = entries.filterNot { it.isFile }
        if (unexpected.isNotEmpty()) {
            throw IOException("Cache video chứa ${unexpected.size} mục không phải tệp; không tự ý xóa thư mục con.")
        }
        var failedDeletes = 0
        entries.forEach { entry ->
            if (!entry.delete() && entry.exists()) {
                failedDeletes++
            }
        }
        if (failedDeletes > 0) {
            throw IOException("Không xóa được $failedDeletes video tạm khỏi cache.")
        }
    }
}
