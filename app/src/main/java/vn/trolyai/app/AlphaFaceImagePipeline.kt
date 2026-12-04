package vn.trolyai.app

import android.graphics.Bitmap
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import java.io.File
import java.io.FileOutputStream
import java.util.UUID

/**
 * First end-to-end still-image AlphaFace pipeline.
 *
 * Detection indices refer to SCRFD's confidence-sorted result lists. The source
 * embedding is extracted from the selected source face, then each requested
 * target face is aligned, swapped by AlphaFace, inverse-warped and composited.
 * Input Bitmaps must already have EXIF orientation applied by the caller.
 */
internal class AlphaFaceImagePipeline(
    private val scrfdModel: File,
    private val arcFaceModel: File,
    private val alphaFaceModel: File,
    private val outputDirectory: File,
    private val intraOpThreads: Int = 2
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
        ScrfdFaceDetector(scrfdModel, intraOpThreads = intraOpThreads).use { detector ->
            return detector.detect(bitmap).mapIndexed { index, face ->
                FaceChoice(index, face.score, face.box.copyOf())
            }
        }
    }

    fun process(
        sourceBitmap: Bitmap,
        targetBitmap: Bitmap,
        sourceFaceIndex: Int = 0,
        targetFaceIndices: Set<Int> = setOf(0)
    ): Result {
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
        require(targetFaceIndices.isNotEmpty()) { "Chưa chọn khuôn mặt đích cần thay." }

        val sourceBgr = Mat()
        val targetBgr = Mat()
        val sourceRgba = Mat()
        val targetRgba = Mat()
        try {
            Utils.bitmapToMat(sourceBitmap, sourceRgba)
            Utils.bitmapToMat(targetBitmap, targetRgba)
            Imgproc.cvtColor(sourceRgba, sourceBgr, Imgproc.COLOR_RGBA2BGR)
            Imgproc.cvtColor(targetRgba, targetBgr, Imgproc.COLOR_RGBA2BGR)

            val detections = ScrfdFaceDetector(
                scrfdModel, intraOpThreads = intraOpThreads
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

            ArcFaceRecognizer(arcFaceModel, intraOpThreads).use { recognizer ->
                val sourceLandmarks = sourceDetections[sourceFaceIndex].landmarks.toAlignmentPoints()
                val sourceEmbedding = recognizer.embedRaw(sourceBgr, sourceLandmarks)
                AlphaFaceSwapper(alphaFaceModel, intraOpThreads).use { swapper ->
                    val orderedTargets = targetFaceIndices.sorted()
                    orderedTargets.forEach { targetIndex ->
                        val detection = targetDetections[targetIndex]
                        val targetLandmarks = detection.landmarks.toAlignmentPoints()
                        val crop = FaceCropWarper.warpAlphaFaceBgr(targetBgr, targetLandmarks)
                        try {
                            val inference = swapper.swapAlignedCrop(crop, sourceEmbedding)
                            val swappedBytes = AlphaFacePostprocessor.outputRgbNchwToBgr8(
                                inference.outputNchw
                            )
                            val swappedCrop = Mat(256, 256, CvType.CV_8UC3)
                            try {
                                swappedCrop.put(0, 0, swappedBytes)
                                compositeCrop(targetBgr, swappedCrop, targetLandmarks, detection.box)
                            } finally {
                                swappedCrop.release()
                            }
                        } finally {
                            crop.release()
                        }
                    }
                }
            }

            if (!outputDirectory.exists()) {
                check(outputDirectory.mkdirs()) { "Không tạo được thư mục ảnh kết quả." }
            }
            val outputFile = File(outputDirectory, "alphaface_${UUID.randomUUID()}.jpg")
            val outputRgba = Mat()
            val outputBitmap = Bitmap.createBitmap(
                targetBgr.cols(), targetBgr.rows(), Bitmap.Config.ARGB_8888
            )
            try {
                Imgproc.cvtColor(targetBgr, outputRgba, Imgproc.COLOR_BGR2RGBA)
                Utils.matToBitmap(outputRgba, outputBitmap)
                FileOutputStream(outputFile).use { stream ->
                    check(outputBitmap.compress(Bitmap.CompressFormat.JPEG, 94, stream)) {
                        "Không mã hóa được ảnh Face Swap."
                    }
                    stream.fd.sync()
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
            sourceBgr.release()
            targetBgr.release()
            sourceRgba.release()
            targetRgba.release()
        }
    }

    private fun compositeCrop(
        targetBgr: Mat,
        swappedCrop: Mat,
        landmarks: List<FaceAlignment.Point>,
        box: FloatArray
    ) {
        val transform = FaceAlignment.estimateSimilarity(
            landmarks, FaceAlignment.arcFace128Template(256, 256)
        )
        val forward = Mat(2, 3, CvType.CV_64F)
        val inverse = Mat()
        val warpedFace = Mat.zeros(targetBgr.rows(), targetBgr.cols(), CvType.CV_8UC3)
        val cropMask = Mat.zeros(256, 256, CvType.CV_8UC1)
        val fullMask = Mat.zeros(targetBgr.rows(), targetBgr.cols(), CvType.CV_8UC1)
        val blended = Mat()
        try {
            forward.put(0, 0, *doubleArrayOf(
                transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
            ))
            Imgproc.invertAffineTransform(forward, inverse)
            Imgproc.warpAffine(
                swappedCrop, warpedFace, inverse,
                Size(targetBgr.cols().toDouble(), targetBgr.rows().toDouble()),
                Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0)
            )

            // Keep the blend region inside the facial oval; feathering is left
            // to seamlessClone, which also adapts luminance to the target frame.
            Imgproc.ellipse(
                cropMask, Point(128.0, 135.0), Size(91.0, 113.0),
                0.0, 0.0, 360.0, Scalar(255.0), -1
            )
            Imgproc.warpAffine(
                cropMask, fullMask, inverse,
                Size(targetBgr.cols().toDouble(), targetBgr.rows().toDouble()),
                Imgproc.INTER_NEAREST, Core.BORDER_CONSTANT, Scalar(0.0)
            )
            val center = Point(
                ((box[0] + box[2]) / 2f).toDouble().coerceIn(1.0, targetBgr.cols() - 2.0),
                ((box[1] + box[3]) / 2f).toDouble().coerceIn(1.0, targetBgr.rows() - 2.0)
            )
            Photo.seamlessClone(
                warpedFace, targetBgr, fullMask, center, blended, Photo.NORMAL_CLONE
            )
            blended.copyTo(targetBgr)
        } finally {
            forward.release()
            inverse.release()
            warpedFace.release()
            cropMask.release()
            fullMask.release()
            blended.release()
        }
    }

    private fun List<ScrfdDecoder.Point>.toAlignmentPoints(): List<FaceAlignment.Point> {
        require(size == 5) { "SCRFD phải trả đúng 5 landmark." }
        return map { FaceAlignment.Point(it.x, it.y) }
    }

    private fun List<ScrfdDecoder.Detection>.toChoices(): List<FaceChoice> =
        mapIndexed { index, detection ->
            FaceChoice(index, detection.score, detection.box.copyOf())
        }
}
