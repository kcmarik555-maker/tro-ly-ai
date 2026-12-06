package vn.trolyai.app

/**
 * Five-point 3D mean-face template extracted from the pinned FaceOcc MAT asset.
 *
 * Source: mertakinstd/FaceOcc face_align/similarity_Lm3D_all.mat
 * Revision: 8d86c9a2c1a0094dbc1a1e5467413b49f8936b32
 * MAT SHA-256: 53b83ce6e35c50ddc3e97603650cef4970320c157e75c241c844f29c1dcba65a
 * Values retain the source MAT float32 values, promoted exactly to Double.
 *
 * Order matches upstream load_lm3d(): left eye, right eye, nose, left mouth,
 * right mouth. This is a geometry asset, not a recognition identity template.
 */
internal object FaceOccCanonicalTemplate {
    val meanFace5: List<FaceOccAlignment.Point3> = listOf(
        FaceOccAlignment.Point3(-0.31148657202720642, 0.29036077857017517, 0.13377952575683594),
        FaceOccAlignment.Point3(0.30979886651039124, 0.28972035646438599, 0.1317952573299408),
        FaceOccAlignment.Point3(0.0032534988131374121, -0.046179324388504028, 0.55244243144989014),
        FaceOccAlignment.Point3(-0.25216928124427795, -0.38133916258811951, 0.22405731678009033),
        FaceOccAlignment.Point3(0.24846619367599487, -0.38128235936164856, 0.22235769033432007)
    )
}
