package vn.trolyai.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.exifinterface.media.ExifInterface
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import java.io.File
import java.io.RandomAccessFile
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max

/** CPU image-mode landmark extraction only; this class does not perform face replacement. */
internal class FaceLandmarkAnalyzer(context: Context, modelFile: File) : AutoCloseable {
    private val modelBuffer: MappedByteBuffer
    private val landmarker: FaceLandmarker

    data class FaceGeometry(val imageWidth: Int, val imageHeight: Int, val landmarks: List<Point>)
    data class Point(val x: Float, val y: Float, val z: Float)

    init {
        require(modelFile.isFile && modelFile.length() > 0L) {
            "Chưa có mô hình Face Landmarker đã tải và xác minh."
        }
        modelBuffer = RandomAccessFile(modelFile, "r").use { file ->
            file.channel.map(FileChannel.MapMode.READ_ONLY, 0L, file.length())
        }
        val base = BaseOptions.builder().setModelAssetBuffer(modelBuffer).build()
        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(base)
            .setRunningMode(RunningMode.IMAGE)
            .setNumFaces(5)
            .setMinFaceDetectionConfidence(0.35f)
            .setMinFacePresenceConfidence(0.35f)
            .build()
        landmarker = FaceLandmarker.createFromOptions(context, options)
    }

    fun analyze(imageFile: File): FaceGeometry {
        require(imageFile.isFile && imageFile.canRead()) { "Không đọc được ảnh đầu vào." }
        val bitmap = decodeOriented(imageFile)
        try {
            val mpImage = BitmapImageBuilder(bitmap).build()
            val faces = try {
                landmarker.detect(mpImage).faceLandmarks()
            } finally {
                mpImage.close()
            }
            require(faces.size == 1) {
                when (faces.size) {
                    0 -> "Không tìm thấy khuôn mặt trong ảnh ${bitmap.width}×${bitmap.height}px sau khi xoay EXIF. Thử ảnh chân dung rõ, đủ sáng, mặt chiếm ít nhất 20% chiều cao ảnh; hoặc cắt ảnh gần khuôn mặt."
                    else -> "Ảnh có ${faces.size} khuôn mặt; phiên bản đầu chỉ hỗ trợ đúng một khuôn mặt."
                }
            }
            val points = faces.first().map { Point(it.x(), it.y(), it.z()) }
            require(points.size >= 400) { "Mô hình trả về dữ liệu mốc khuôn mặt không đầy đủ." }
            return FaceGeometry(bitmap.width, bitmap.height, points)
        } finally {
            bitmap.recycle()
        }
    }

    private fun decodeOriented(file: File): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Tệp không phải ảnh raster hợp lệ." }
        val longestEdge = max(bounds.outWidth, bounds.outHeight)
        var sample = 1
        while (longestEdge / sample > 1024) sample *= 2
        val decoded = BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }) ?: throw IllegalArgumentException("Không giải mã được ảnh.")
        val orientation = try {
            ExifInterface(file.absolutePath).getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
            )
        } catch (_: Exception) { ExifInterface.ORIENTATION_NORMAL }
        val degrees = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        if (degrees == 0f) return decoded
        val matrix = Matrix().apply { postRotate(degrees) }
        val oriented = Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true)
        if (oriented !== decoded) decoded.recycle()
        return oriented
    }

    override fun close() { landmarker.close() }
}
