package vn.trolyai.app

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Warps an OpenCV BGR frame into the AlphaFace 256 crop using five SCRFD points.
 * The returned Mat is owned by the caller and must be released.
 */
internal object FaceCropWarper {
    fun warpAlphaFaceBgr(
        frameBgr: Mat,
        landmarks: List<FaceAlignment.Point>
    ): Mat {
        require(!frameBgr.empty()) { "Ảnh khung hình rỗng." }
        require(frameBgr.type() == CvType.CV_8UC3) {
            "Ảnh căn chỉnh phải là BGR 8-bit, 3 kênh."
        }
        val transform = FaceAlignment.estimateSimilarityRobust(
            landmarks,
            FaceAlignment.arcFace128Template(256, 256)
        )
        val affine = Mat(2, 3, CvType.CV_64F)
        val crop = Mat()
        try {
            affine.put(0, 0, *doubleArrayOf(
                transform.m00.toDouble(), transform.m01.toDouble(), transform.m02.toDouble(),
                transform.m10.toDouble(), transform.m11.toDouble(), transform.m12.toDouble()
            ))
            // Match FaceFusion warp_face_by_face_landmark_5: INTER_AREA and
            // BORDER_REPLICATE, with the matrix mapping source to crop coordinates.
            Imgproc.warpAffine(
                frameBgr,
                crop,
                affine,
                Size(256.0, 256.0),
                Imgproc.INTER_AREA,
                org.opencv.core.Core.BORDER_REPLICATE
            )
            return crop
        } catch (error: Throwable) {
            crop.release()
            throw error
        } finally {
            affine.release()
        }
    }
}
