package vn.trolyai.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.exifinterface.media.ExifInterface
import android.util.Base64
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.CvException
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat6
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.MatOfInt
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import org.opencv.android.Utils
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min

/**
 * CPU geometric face transfer. This is a landmark warp + seamless composite,
 * not neural identity synthesis. Images are capped at 1024px on the long edge.
 */
internal class FaceSwapImageProcessor {
    data class Result(val outputFile: File, val previewDataUrl: String, val triangleCount: Int)

    companion object {
        private val TRIANGLE_LANDMARKS = intArrayOf(
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
            379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
            234, 127, 162, 21, 54, 103, 67, 109,
            33, 133, 159, 145, 160, 144, 153, 154, 155, 173, 246, 161,
            362, 263, 386, 374, 387, 373, 380, 381, 382, 398, 466, 388,
            1, 2, 4, 5, 6, 19, 94, 168, 197, 195, 98, 97, 2, 0, 13, 14,
            17, 18, 200, 199, 175, 171, 152, 164, 78, 80, 81, 82, 87, 88,
            95
        )
        private val FACE_OVAL = intArrayOf(
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        )
    }

    fun process(sourceFile: File, targetFile: File, source: FaceLandmarkAnalyzer.FaceGeometry,
                target: FaceLandmarkAnalyzer.FaceGeometry, outputDir: File): Result {
        check(OpenCVLoader.initLocal()) { "Không khởi tạo được OpenCV native runtime." }
        require(source.landmarks.size >= 400 && target.landmarks.size >= 400) {
            "Thiếu mốc khuôn mặt để ghép ảnh."
        }
        val sourceBitmap = decodeOriented(sourceFile)
        val targetBitmap = decodeOriented(targetFile)
        require(sourceBitmap.width == source.imageWidth && sourceBitmap.height == source.imageHeight &&
            targetBitmap.width == target.imageWidth && targetBitmap.height == target.imageHeight) {
            "Kích thước ảnh thay đổi giữa bước nhận diện và ghép."
        }
        val srcRgba = Mat()
        val dstRgba = Mat()
        val srcRgb = Mat()
        val dstRgb = Mat()
        val warped = Mat.zeros(targetBitmap.height, targetBitmap.width, CvType.CV_8UC3)
        val mask = Mat.zeros(targetBitmap.height, targetBitmap.width, CvType.CV_8UC1)
        var output = Mat()
        try {
            Utils.bitmapToMat(sourceBitmap, srcRgba)
            Utils.bitmapToMat(targetBitmap, dstRgba)
            Imgproc.cvtColor(srcRgba, srcRgb, Imgproc.COLOR_RGBA2RGB)
            Imgproc.cvtColor(dstRgba, dstRgb, Imgproc.COLOR_RGBA2RGB)

            val targetPoints = target.landmarks
            val sourcePoints = source.landmarks
            val subdivision = org.opencv.imgproc.Subdiv2D(
                Rect(0, 0, targetBitmap.width, targetBitmap.height)
            )
            val inserted = ArrayList<Pair<Int, Point>>()
            for (index in TRIANGLE_LANDMARKS.distinct()) {
                if (index !in targetPoints.indices || index !in sourcePoints.indices) continue
                val p = Point(
                    (targetPoints[index].x * targetBitmap.width).toDouble()
                        .coerceIn(1.0, (targetBitmap.width - 2).toDouble()),
                    (targetPoints[index].y * targetBitmap.height).toDouble()
                        .coerceIn(1.0, (targetBitmap.height - 2).toDouble())
                )
                if (inserted.none { distanceSquared(it.second, p) < 1.0 }) {
                    subdivision.insert(p)
                    inserted.add(index to p)
                }
            }
            require(inserted.size >= 30) { "Không đủ điểm hình học để tạo lưới khuôn mặt." }

            val triangles = MatOfFloat6()
            subdivision.getTriangleList(triangles)
            val triangleData = triangles.toArray()
            triangles.release()
            var warpedCount = 0
            for (offset in triangleData.indices step 6) {
                if (offset + 5 >= triangleData.size) break
                val targetTri = arrayOf(
                    Point(triangleData[offset].toDouble(), triangleData[offset + 1].toDouble()),
                    Point(triangleData[offset + 2].toDouble(), triangleData[offset + 3].toDouble()),
                    Point(triangleData[offset + 4].toDouble(), triangleData[offset + 5].toDouble())
                )
                if (targetTri.any { it.x < 0 || it.y < 0 ||
                        it.x >= targetBitmap.width || it.y >= targetBitmap.height }) continue
                val indices = targetTri.map { point ->
                    inserted.minByOrNull { distanceSquared(it.second, point) }
                        ?.takeIf { distanceSquared(it.second, point) <= 4.0 }?.first
                }
                if (indices.any { it == null }) continue
                val srcTri = indices.map { idx ->
                    val landmark = sourcePoints[idx!!]
                    Point(
                        (landmark.x * sourceBitmap.width).toDouble(),
                        (landmark.y * sourceBitmap.height).toDouble()
                    )
                }.toTypedArray()
                if (srcTri.any { it.x < 0 || it.y < 0 ||
                        it.x >= sourceBitmap.width || it.y >= sourceBitmap.height }) continue
                warpTriangle(srcRgb, warped, srcTri, targetTri)
                warpedCount++
            }
            require(warpedCount >= 20) { "Lưới tam giác không đủ vùng phủ khuôn mặt." }

            val ovalPoints = FACE_OVAL.map { index ->
                val p = targetPoints[index]
                Point(
                    (p.x * targetBitmap.width).toDouble().coerceIn(0.0, (targetBitmap.width - 1).toDouble()),
                    (p.y * targetBitmap.height).toDouble().coerceIn(0.0, (targetBitmap.height - 1).toDouble())
                )
            }
            val oval = MatOfPoint(*ovalPoints.toTypedArray())
            val hullIndices = MatOfInt()
            val hullMat = MatOfPoint()
            val hullBounds: Rect
            try {
                Imgproc.convexHull(oval, hullIndices)
                val hullArray = hullIndices.toArray().map { ovalPoints[it] }.toTypedArray()
                require(hullArray.size >= 3) { "Không tạo được mặt nạ khuôn mặt." }
                hullMat.fromArray(*hullArray)
                Imgproc.fillConvexPoly(mask, hullMat, Scalar(255.0))
                hullBounds = Imgproc.boundingRect(hullMat)
            } finally {
                oval.release()
                hullIndices.release()
            }
            val center = Point(hullBounds.x + hullBounds.width / 2.0, hullBounds.y + hullBounds.height / 2.0)
            try {
                Photo.seamlessClone(warped, dstRgb, mask, center, output, Photo.NORMAL_CLONE)
            } catch (_: CvException) {
                output = dstRgb.clone()
                warped.copyTo(output, mask)
            }
            if (!outputDir.exists()) check(outputDir.mkdirs()) { "Không tạo được thư mục ảnh kết quả." }
            val outputFile = File(outputDir, "face_swap_${System.currentTimeMillis()}.jpg")
            val outRgba = Mat()
            val resultBitmap = Bitmap.createBitmap(targetBitmap.width, targetBitmap.height, Bitmap.Config.ARGB_8888)
            try {
                Imgproc.cvtColor(output, outRgba, Imgproc.COLOR_RGB2RGBA)
                Utils.matToBitmap(outRgba, resultBitmap)
                FileOutputStream(outputFile).use { stream ->
                    check(resultBitmap.compress(Bitmap.CompressFormat.JPEG, 94, stream)) {
                        "Không mã hóa được ảnh kết quả."
                    }
                    stream.fd.sync()
                }
                val preview = Bitmap.createScaledBitmap(
                    resultBitmap,
                    min(512, resultBitmap.width),
                    max(1, (resultBitmap.height * min(512.0 / resultBitmap.width, 512.0 / resultBitmap.height)).toInt()),
                    true
                )
                val bytes = ByteArrayOutputStream()
                preview.compress(Bitmap.CompressFormat.JPEG, 82, bytes)
                val dataUrl = "data:image/jpeg;base64," +
                    Base64.encodeToString(bytes.toByteArray(), Base64.NO_WRAP)
                if (preview !== resultBitmap) preview.recycle()
                return Result(outputFile, dataUrl, warpedCount)
            } finally {
                outRgba.release()
                resultBitmap.recycle()
                hullMat.release()
            }
        } finally {
            srcRgba.release(); dstRgba.release(); srcRgb.release(); dstRgb.release()
            warped.release(); mask.release(); output.release()
            sourceBitmap.recycle(); targetBitmap.recycle()
        }
    }

    private fun warpTriangle(source: Mat, destination: Mat, sourceTriangle: Array<Point>,
                             destinationTriangle: Array<Point>) {
        val sourceTriangleMat = MatOfPoint(*sourceTriangle)
        val destinationTriangleMat = MatOfPoint(*destinationTriangle)
        val sourceRect: Rect
        val destinationRect: Rect
        try {
            sourceRect = Imgproc.boundingRect(sourceTriangleMat)
            destinationRect = Imgproc.boundingRect(destinationTriangleMat)
        } finally {
            sourceTriangleMat.release()
            destinationTriangleMat.release()
        }
        if (sourceRect.width < 2 || sourceRect.height < 2 ||
            destinationRect.width < 2 || destinationRect.height < 2) return
        val sourceLocal = sourceTriangle.map {
            Point(it.x - sourceRect.x, it.y - sourceRect.y)
        }.toTypedArray()
        val destinationLocal = destinationTriangle.map {
            Point(it.x - destinationRect.x, it.y - destinationRect.y)
        }.toTypedArray()
        val sourceLocalMat = MatOfPoint2f(*sourceLocal)
        val destinationLocalMat = MatOfPoint2f(*destinationLocal)
        val transform = try {
            Imgproc.getAffineTransform(sourceLocalMat, destinationLocalMat)
        } finally {
            sourceLocalMat.release()
            destinationLocalMat.release()
        }
        val sourceRoi = source.submat(sourceRect)
        val destinationRoi = destination.submat(destinationRect)
        val warpedRoi = Mat()
        val triangleMask = Mat.zeros(destinationRect.height, destinationRect.width, CvType.CV_8UC1)
        val destinationMaskPolygon = MatOfPoint(*destinationLocal)
        try {
            Imgproc.warpAffine(
                sourceRoi, warpedRoi, transform,
                Size(destinationRect.width.toDouble(), destinationRect.height.toDouble()),
                Imgproc.INTER_LINEAR, Core.BORDER_REFLECT_101
            )
            Imgproc.fillConvexPoly(triangleMask, destinationMaskPolygon, Scalar(255.0))
            warpedRoi.copyTo(destinationRoi, triangleMask)
        } finally {
            transform.release(); sourceRoi.release(); destinationRoi.release()
            warpedRoi.release(); triangleMask.release(); destinationMaskPolygon.release()
        }
    }

    private fun decodeOriented(file: File): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Tệp ảnh không hợp lệ." }
        val longest = max(bounds.outWidth, bounds.outHeight)
        var sample = 1
        while (longest / sample > 1024) sample *= 2
        val bitmap = BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply {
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
        if (degrees == 0f) return bitmap
        val oriented = Bitmap.createBitmap(
            bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(degrees) }, true
        )
        if (oriented !== bitmap) bitmap.recycle()
        return oriented
    }

    private fun distanceSquared(a: Point, b: Point): Double {
        val dx = a.x - b.x
        val dy = a.y - b.y
        return dx * dx + dy * dy
    }
}
