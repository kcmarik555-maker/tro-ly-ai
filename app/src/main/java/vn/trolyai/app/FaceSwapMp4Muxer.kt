package vn.trolyai.app

import android.media.MediaCodec
import android.media.MediaFormat
import android.media.MediaMuxer
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.util.UUID

/**
 * Transactional MP4 muxer for already-encoded audio/video samples.
 *
 * The caller MUST pass an app-private output directory (for example,
 * Context.getFilesDir() or a dedicated subdirectory beneath it). This class
 * validates that the directory is writable, but cannot determine whether it
 * is private to the application.
 *
 * This class does not encode frames or audio. Output is usable only after finish().
 */
internal class FaceSwapMp4Muxer(
    outputDirectory: File,
    rotationDegrees: Int = 0,
    private val maxOutputBytes: Long = DEFAULT_MAX_OUTPUT_BYTES
) : Closeable {

    companion object {
        const val DEFAULT_MAX_OUTPUT_BYTES = 1024L * 1024L * 1024L
    }

    private val outputFile: File
    private var muxer: MediaMuxer? = null
    private var videoTrack = -1
    private var audioTrack = -1
    private var started = false
    private var finished = false
    private var closed = false
    private var lastVideoPtsUs = Long.MIN_VALUE
    private var lastAudioPtsUs = Long.MIN_VALUE
    private var videoSampleCount = 0L
    private var audioSampleCount = 0L

    init {
        require(rotationDegrees in setOf(0, 90, 180, 270)) {
            "Thông tin xoay video không hợp lệ."
        }
        require(maxOutputBytes > 0L) { "Giới hạn dung lượng đầu ra không hợp lệ." }
        if (!outputDirectory.exists() && !outputDirectory.mkdirs()) {
            throw IOException("Không tạo được thư mục video đầu ra.")
        }
        if (!outputDirectory.isDirectory || !outputDirectory.canWrite()) {
            throw IOException("Không thể ghi vào thư mục video đầu ra.")
        }
        outputFile = File(outputDirectory, "faceswap-${UUID.randomUUID()}.mp4")
        try {
            muxer = MediaMuxer(
                outputFile.absolutePath,
                MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4
            ).apply {
                if (rotationDegrees != 0) setOrientationHint(rotationDegrees)
            }
        } catch (failure: Exception) {
            outputFile.delete()
            throw IOException("Không khởi tạo được bộ ghép MP4.", failure)
        }
    }

    @Synchronized
    @Throws(IOException::class)
    fun addVideoTrack(format: MediaFormat) {
        checkCanAddTrack()
        if (videoTrack >= 0) throw IllegalStateException("Track video đã được thêm.")
        videoTrack = try {
            muxer!!.addTrack(format)
        } catch (failure: Exception) {
            failAndDelete()
            throw IOException("Không thêm được track video.", failure)
        }
    }

    @Synchronized
    @Throws(IOException::class)
    fun addAudioTrack(format: MediaFormat) {
        checkCanAddTrack()
        if (audioTrack >= 0) throw IllegalStateException("Track âm thanh đã được thêm.")
        audioTrack = try {
            muxer!!.addTrack(format)
        } catch (failure: Exception) {
            failAndDelete()
            throw IOException("Không thêm được track âm thanh.", failure)
        }
    }

    @Synchronized
    @Throws(IOException::class)
    fun start() {
        check(!closed && !finished) { "Muxer đã đóng." }
        if (started) throw IllegalStateException("Muxer đã bắt đầu.")
        if (videoTrack < 0) throw IOException("Không có track video đầu ra.")
        try {
            muxer!!.start()
            started = true
        } catch (failure: Exception) {
            failAndDelete()
            throw IOException("Không thể bắt đầu ghép MP4.", failure)
        }
    }

    @Synchronized
    @Throws(IOException::class)
    fun writeVideoSample(data: java.nio.ByteBuffer, info: MediaCodec.BufferInfo) {
        writeSample(videoTrack, data, info, true)
    }

    @Synchronized
    @Throws(IOException::class)
    fun writeAudioSample(data: java.nio.ByteBuffer, info: MediaCodec.BufferInfo) {
        writeSample(audioTrack, data, info, false)
    }

    @Synchronized
    @Throws(IOException::class)
    private fun writeSample(
        track: Int,
        data: java.nio.ByteBuffer,
        info: MediaCodec.BufferInfo,
        isVideo: Boolean
    ) {
        check(!closed && !finished && started) { "Muxer chưa sẵn sàng." }
        if (track < 0) {
            failAndDelete()
            throw IOException(if (isVideo) "Chưa có track video." else "Không có track âm thanh.")
        }
        if (info.size <= 0) return
        if (info.offset < 0 || info.offset.toLong() + info.size > data.limit().toLong()) {
            failAndDelete()
            throw IOException("Vùng dữ liệu codec không hợp lệ.")
        }
        if (info.presentationTimeUs < 0L) {
            failAndDelete()
            throw IOException("Timestamp mẫu codec không hợp lệ.")
        }
        val previousPts = if (isVideo) lastVideoPtsUs else lastAudioPtsUs
        if (info.presentationTimeUs <= previousPts) {
            failAndDelete()
            throw IOException("Timestamp mẫu không tăng đơn điệu.")
        }
        if (outputFile.length() > maxOutputBytes) {
            failAndDelete()
            throw IOException("Video đầu ra vượt giới hạn dung lượng.")
        }
        val sampleInfo = MediaCodec.BufferInfo().apply {
            set(info.offset, info.size, info.presentationTimeUs, info.flags)
        }
        try {
            muxer!!.writeSampleData(track, data, sampleInfo)
        } catch (failure: Exception) {
            failAndDelete()
            throw IOException("Ghi mẫu MP4 thất bại.", failure)
        }
        if (isVideo) {
            lastVideoPtsUs = info.presentationTimeUs
            videoSampleCount++
        } else {
            lastAudioPtsUs = info.presentationTimeUs
            audioSampleCount++
        }
        if (outputFile.length() > maxOutputBytes) {
            failAndDelete()
            throw IOException("Video đầu ra vượt giới hạn dung lượng.")
        }
    }

    @Synchronized
    @Throws(IOException::class)
    fun finish(): File {
        check(!closed && !finished) { "Muxer đã đóng." }
        if (!started || videoSampleCount == 0L || lastVideoPtsUs == Long.MIN_VALUE) {
            failAndDelete()
            throw IOException("Không có khung hình video để hoàn tất MP4.")
        }
        if (audioTrack >= 0 && audioSampleCount == 0L) {
            failAndDelete()
            throw IOException("Track âm thanh đã thêm nhưng không có mẫu âm thanh.")
        }
        try {
            muxer?.stop()
            muxer?.release()
            muxer = null
            started = false
            closed = true
            if (!outputFile.isFile || outputFile.length() <= 0L || outputFile.length() > maxOutputBytes) {
                throw IOException("Tệp MP4 hoàn tất không hợp lệ hoặc vượt giới hạn.")
            }
            // Mark success only after validating the finalized file. If
            // validation fails, the catch path must still delete the artifact.
            finished = true
            return outputFile
        } catch (failure: Exception) {
            failAndDelete()
            if (failure is IOException) throw failure
            throw IOException("Không thể hoàn tất MP4.", failure)
        }
    }

    @Synchronized
    fun abort() {
        failAndDelete()
    }

    /** Sample counts are exposed for diagnostics; they do not imply A/V sync. */
    @Synchronized
    fun sampleCounts(): Pair<Long, Long> = Pair(videoSampleCount, audioSampleCount)

    @Synchronized
    override fun close() {
        if (!finished) failAndDelete()
    }

    private fun checkCanAddTrack() {
        check(!closed && !finished && !started) { "Không thể thêm track sau khi muxer bắt đầu." }
    }

    private fun failAndDelete() {
        try {
            muxer?.let { current ->
                if (started) {
                    try { current.stop() } catch (_: Exception) { }
                }
                try { current.release() } catch (_: Exception) { }
            }
        } finally {
            muxer = null
            started = false
            closed = true
            if (!finished) outputFile.delete()
        }
    }
}
