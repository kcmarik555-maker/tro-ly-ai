package vn.trolyai.app

import android.graphics.Bitmap
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.util.UUID

/**
 * A still image is processed as a one-frame sequence through the same stateful
 * AlphaFace processor used by video. Detection indices refer to SCRFD's
 * confidence-sorted results. Input Bitmaps must already have EXIF orientation.
 */
internal class AlphaFaceImagePipeline(
    private val scrfdModel: File,
    private val arcFaceModel: File,
    private val alphaFaceModel: File,
    private val outputDirectory: File,
    private val landmarkContext: android.content.Context,
    private val faceLandmarkerModel: File,
    private val intraOpThreads: Int = 2,
    private val preferNnapi: Boolean = true
) {
    data class FaceChoice(
        val index: Int,
        val score: Float,
        val box: FloatArray
    )

    data class Result(
        val outputFile: File,
        val sourceFaces: List<FaceChoice>,
        val targetFaces: List<FaceChoice>,
        val swappedTargetIndices: List<Int>
    )

    fun detectFaces(bitmap: Bitmap): List<FaceChoice> {
        require(!bitmap.isRecycled && bitmap.width > 0 && bitmap.height > 0) {
            "Ảnh nhận diện không hợp lệ."
        }
        ScrfdFaceDetector(scrfdModel, intraOpThreads = intraOpThreads, preferNnapi = preferNnapi).use { detector ->
            return detector.detect(bitmap).mapIndexed { index, face ->
                FaceChoice(index, face.score, face.box.copyOf())
            }
        }
    }

    fun process(
        sourceBitmap: Bitmap,
        targetBitmap: Bitmap,
        sourceFaceIndex: Int = 0,
        targetFaceIndices: Set<Int> = setOf(0),
        onProgress: (step: Int, message: String) -> Unit = { _, _ -> }
    ): Result {
        onProgress(1, "Kiểm tra ảnh đầu vào và khởi tạo OpenCV")
        require(OpenCVLoader.initLocal()) { "Không khởi tạo được OpenCV native runtime." }
        require(!sourceBitmap.isRecycled && !targetBitmap.isRecycled) {
            "Ảnh nguồn hoặc ảnh đích đã được giải phóng."
        }
        require(sourceBitmap.width > 0 && sourceBitmap.height > 0 &&
            targetBitmap.width > 0 && targetBitmap.height > 0) { "Kích thước ảnh không hợp lệ." }
        val maxPixels = 6_000_000L
        require(sourceBitmap.width.toLong() * sourceBitmap.height <= maxPixels &&
            targetBitmap.width.toLong() * targetBitmap.height <= maxPixels &&
            maxOf(sourceBitmap.width, sourceBitmap.height, targetBitmap.width, targetBitmap.height) <= 2560) {
            "Ảnh quá lớn cho xử lý an toàn trên điện thoại; hãy giảm cạnh dài xuống tối đa 2560 px và 6 MP."
        }
        require(targetFaceIndices.isNotEmpty() && targetFaceIndices.size <= 5) {
            "Chọn từ 1 đến 5 khuôn mặt đích."
        }

        val targetRgba = Mat()
        val targetBgr = Mat()
        try {
            onProgress(2, "Phát hiện khuôn mặt nguồn và ảnh đích bằng SCRFD")
            val detections = ScrfdFaceDetector(
                scrfdModel, intraOpThreads = intraOpThreads, preferNnapi = preferNnapi
            ).use { detector ->
                detector.detect(sourceBitmap) to detector.detect(targetBitmap)
            }
            val sourceDetections = detections.first
            val targetDetections = detections.second
            require(sourceFaceIndex in sourceDetections.indices) {
                "Không tìm thấy khuôn mặt nguồn ở lựa chọn số ${sourceFaceIndex + 1}."
            }
            val invalidTargets = targetFaceIndices.filter { it !in targetDetections.indices }
            require(invalidTargets.isEmpty()) {
                "Lựa chọn khuôn mặt đích không hợp lệ: ${invalidTargets.joinToString()}."
            }
            onProgress(3, "Đã nhận diện và xác nhận lựa chọn khuôn mặt")

            Utils.bitmapToMat(targetBitmap, targetRgba)
            Imgproc.cvtColor(targetRgba, targetBgr, Imgproc.COLOR_RGBA2BGR)
            onProgress(4, "Chuẩn bị ảnh đích cho mô hình AlphaFace")

            // One still image is simply the first and only frame of a sequence.
            AlphaFaceVideoFrameProcessor(
                sourceBitmap = sourceBitmap,
                sourceFaceIndex = sourceFaceIndex,
                scrfdModel = scrfdModel,
                arcFaceModel = arcFaceModel,
                alphaFaceModel = alphaFaceModel,
                intraOpThreads = intraOpThreads,
                landmarkContext = landmarkContext,
                faceLandmarkerModel = faceLandmarkerModel,
                requireFaceMesh = true,
                preferNnapi = preferNnapi
            ).use { processor ->
                onProgress(5, "Đang suy luận AlphaFace, căn chỉnh và ghép mặt nạ")
                val frameResult = processor.processFirstFrame(targetBgr, targetFaceIndices)
                // A still image is a one-frame video: enforce the same fail-closed
                // guarantee as MP4/GIF so an incomplete first-frame swap is never saved.
                FaceSwapFrameGuard.requireAllSelectedFacesSwapped(
                    frameResult, targetFaceIndices.size
                )
            }
            onProgress(6, "Hoán đổi khuôn mặt hoàn tất, đang chuẩn bị lưu ảnh")

            if (!outputDirectory.exists()) {
                check(outputDirectory.mkdirs()) { "Không tạo được thư mục ảnh kết quả." }
            }
            val outputFile = File(outputDirectory, "alphaface_${UUID.randomUUID()}.jpg")
            val temporaryFile = File.createTempFile("alphaface-image-", ".part", outputDirectory)
            val outputRgba = Mat()
            val outputBitmap = Bitmap.createBitmap(
                targetBgr.cols(), targetBgr.rows(), Bitmap.Config.ARGB_8888
            )
            onProgress(7, "Đang mã hóa và ghi ảnh kết quả")
            try {
                try {
                    Imgproc.cvtColor(targetBgr, outputRgba, Imgproc.COLOR_BGR2RGBA)
                    Utils.matToBitmap(outputRgba, outputBitmap)
                    FileOutputStream(temporaryFile).use { stream ->
                        check(outputBitmap.compress(Bitmap.CompressFormat.JPEG, 94, stream)) {
                            "Không mã hóa được ảnh Face Swap."
                        }
                        stream.fd.sync()
                    }
                    try {
                        java.nio.file.Files.move(
                            temporaryFile.toPath(),
                            outputFile.toPath(),
                            java.nio.file.StandardCopyOption.ATOMIC_MOVE
                        )
                    } catch (unsupported: java.nio.file.AtomicMoveNotSupportedException) {
                        throw IllegalStateException(
                            "Bộ nhớ không hỗ trợ lưu ảnh Face Swap nguyên tử; đã hủy tệp tạm.",
                            unsupported
                        )
                    }
                    onProgress(8, "Hoàn tất lưu ảnh Face Swap")
                } catch (error: Exception) {
                    temporaryFile.delete()
                    throw error
                }
            } finally {
                outputRgba.release()
                outputBitmap.recycle()
            }

            return Result(
                outputFile = outputFile,
                sourceFaces = sourceDetections.toChoices(),
                targetFaces = targetDetections.toChoices(),
                swappedTargetIndices = targetFaceIndices.sorted()
            )
        } finally {
            targetBgr.release()
            targetRgba.release()
        }
    }

    private fun List<ScrfdDecoder.Detection>.toChoices(): List<FaceChoice> =
        mapIndexed { index, detection ->
            FaceChoice(index, detection.score, detection.box.copyOf())
        }
}
