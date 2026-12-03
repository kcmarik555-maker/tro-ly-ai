package vn.trolyai.app

/** Conservative power-of-two sampling for BitmapFactory image decoding. */
internal object FaceSwapImageSampling {
    fun chooseInSampleSize(
        width: Int,
        height: Int,
        maxDimension: Int,
        maxPixels: Long? = null
    ): Int {
        require(width > 0 && height > 0 && maxDimension > 0)
        require(maxPixels == null || maxPixels > 0L)
        var sample = 1
        while (true) {
            // Use ceiling division: decoder rounding must never push the estimate
            // above the requested pixel budget.
            val sampledWidth = (width.toLong() + sample - 1L) / sample
            val sampledHeight = (height.toLong() + sample - 1L) / sample
            val exceedsDimension = sampledWidth > maxDimension || sampledHeight > maxDimension
            val exceedsPixels = maxPixels != null &&
                sampledWidth * sampledHeight > maxPixels
            if (!exceedsDimension && !exceedsPixels) return sample
            check(sample <= (1 shl 29)) { "Ảnh có kích thước vượt giới hạn giải mã." }
            sample *= 2
        }
    }
}
