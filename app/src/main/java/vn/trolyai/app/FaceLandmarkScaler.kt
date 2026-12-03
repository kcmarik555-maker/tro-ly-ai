package vn.trolyai.app

/**
 * Maps detector landmarks from the downscaled, EXIF-oriented image into the
 * separately decoded output image. Independent X/Y ratios are intentional:
 * power-of-two BitmapFactory sampling and pixel-budget limits can round axes.
 */
internal object FaceLandmarkScaler {
    fun scale(
        points: List<FaceAlignment.Point>,
        fromWidth: Int,
        fromHeight: Int,
        toWidth: Int,
        toHeight: Int
    ): List<FaceAlignment.Point> {
        require(fromWidth > 0 && fromHeight > 0 && toWidth > 0 && toHeight > 0) {
            "Kích thước ảnh phải lớn hơn 0."
        }
        val scaleX = toWidth.toFloat() / fromWidth
        val scaleY = toHeight.toFloat() / fromHeight
        return points.map { point ->
            require(point.x.isFinite() && point.y.isFinite()) {
                "Tọa độ landmark không hợp lệ."
            }
            FaceAlignment.Point(point.x * scaleX, point.y * scaleY)
        }
    }
}
