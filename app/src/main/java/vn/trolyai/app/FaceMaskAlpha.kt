package vn.trolyai.app

import kotlin.math.sqrt

/**
 * Builds a smooth, feathered elliptical alpha mask in aligned-crop coordinates.
 * The signed-distance approximation keeps the feather width in pixels rather
 * than making it disproportionately wide along the short ellipse axis.
 */
internal object FaceMaskAlpha {
    fun create(
        width: Int,
        height: Int,
        centerX: Double,
        centerY: Double,
        radiusX: Double,
        radiusY: Double,
        featherWidth: Double
    ): ByteArray {
        require(width > 0 && height > 0)
        require(centerX.isFinite() && centerY.isFinite())
        require(radiusX.isFinite() && radiusX > 0.0)
        require(radiusY.isFinite() && radiusY > 0.0)
        require(featherWidth.isFinite() && featherWidth > 0.0)
        val result = ByteArray(Math.multiplyExact(width, height))
        val distanceScale = minOf(radiusX, radiusY)
        val halfFeather = featherWidth / 2.0
        for (y in 0 until height) {
            val dy = (y - centerY) / radiusY
            for (x in 0 until width) {
                val dx = (x - centerX) / radiusX
                val signedDistance = (1.0 - sqrt(dx * dx + dy * dy)) * distanceScale
                val t = ((signedDistance + halfFeather) / featherWidth).coerceIn(0.0, 1.0)
                val smooth = t * t * (3.0 - 2.0 * t)
                result[y * width + x] = (smooth * 255.0 + 0.5).toInt().toByte()
            }
        }
        return result
    }
}
