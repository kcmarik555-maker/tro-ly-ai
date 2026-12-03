package vn.trolyai.app

import kotlin.math.max
import kotlin.math.min

/**
 * SCRFD 2.5G output decoder matching FaceFusion's SCRFD head ordering.
 *
 * The ONNX graph returns 9 tensors: scores for strides 8/16/32,
 * box distances for strides 8/16/32, then five-point landmark
 * distances for strides 8/16/32. This class only decodes model outputs;
 * it does not perform image resize, normalization, or inference.
 */
internal object ScrfdDecoder {
    data class Point(val x: Float, val y: Float)
    data class Detection(
        val box: FloatArray, // x1, y1, x2, y2 in original-image pixels
        val score: Float,
        val landmarks: List<Point>
    )

    private val strides = intArrayOf(8, 16, 32)
    private const val ANCHORS_PER_LOCATION = 2

    /**
     * @param outputs outputs in ONNX graph order: scores[0..2], boxes[3..5],
     * landmarks[6..8], each flattened in row-major tensor order.
     * @param inputWidth/inputHeight detector canvas dimensions (e.g. 640x640).
     * @param resizedWidth/resizedHeight actual image dimensions after aspect-fit resize.
     * @param originalWidth/originalHeight source frame dimensions before resize.
     */
    fun decode(
        outputs: List<FloatArray>,
        inputWidth: Int,
        inputHeight: Int,
        resizedWidth: Int,
        resizedHeight: Int,
        originalWidth: Int,
        originalHeight: Int,
        scoreThreshold: Float = 0.5f,
        nmsThreshold: Float = 0.4f
    ): List<Detection> {
        require(outputs.size == 9) { "SCRFD cần đúng 9 tensor đầu ra." }
        require(inputWidth > 0 && inputHeight > 0 &&
            resizedWidth > 0 && resizedHeight > 0 &&
            originalWidth > 0 && originalHeight > 0) { "Kích thước ảnh không hợp lệ." }
        require(scoreThreshold in 0f..1f && nmsThreshold in 0f..1f) {
            "Ngưỡng SCRFD phải nằm trong khoảng 0..1."
        }

        val ratioX = originalWidth.toFloat() / resizedWidth
        val ratioY = originalHeight.toFloat() / resizedHeight
        val candidates = ArrayList<Detection>()

        strides.forEachIndexed { level, stride ->
            require(inputWidth % stride == 0 && inputHeight % stride == 0) {
                "Kích thước đầu vào phải chia hết cho stride $stride."
            }
            val gridWidth = inputWidth / stride
            val gridHeight = inputHeight / stride
            val anchorCount = gridWidth * gridHeight * ANCHORS_PER_LOCATION
            val scores = outputs[level]
            val boxDistances = outputs[level + 3]
            val landmarkDistances = outputs[level + 6]
            require(scores.size == anchorCount &&
                boxDistances.size == anchorCount * 4 &&
                landmarkDistances.size == anchorCount * 10) {
                "Shape đầu ra SCRFD không khớp stride $stride: anchors=$anchorCount, " +
                    "scores=${scores.size}, boxes=${boxDistances.size}, landmarks=${landmarkDistances.size}."
            }

            // FaceFusion create_static_anchors() uses:
            // x, y = numpy.mgrid[:width, :height]; stack((y, x)).
            // In row-major order, the second grid index is image X and the
            // first grid index is image Y. Keep that axis swap explicit.
            var anchorIndex = 0
            for (gridY in 0 until gridWidth) {
                for (gridX in 0 until gridHeight) {
                    val centerX = (gridX * stride).toFloat()
                    val centerY = (gridY * stride).toFloat()
                    repeat(ANCHORS_PER_LOCATION) {
                        val score = scores[anchorIndex]
                        if (score.isFinite() && score >= scoreThreshold) {
                            val offset = anchorIndex * 4
                            val x1 = (centerX - boxDistances[offset] * stride) * ratioX
                            val y1 = (centerY - boxDistances[offset + 1] * stride) * ratioY
                            val x2 = (centerX + boxDistances[offset + 2] * stride) * ratioX
                            val y2 = (centerY + boxDistances[offset + 3] * stride) * ratioY
                            val landmarkOffset = anchorIndex * 10
                            val points = ArrayList<Point>(5)
                            for (point in 0 until 5) {
                                val px = centerX + landmarkDistances[landmarkOffset + point * 2] * stride
                                val py = centerY + landmarkDistances[landmarkOffset + point * 2 + 1] * stride
                                points += Point(px * ratioX, py * ratioY)
                            }
                            if (x2 > x1 && y2 > y1 &&
                                listOf(x1, y1, x2, y2).all { it.isFinite() } &&
                                points.all { it.x.isFinite() && it.y.isFinite() }) {
                                candidates += Detection(floatArrayOf(x1, y1, x2, y2), score, points)
                            }
                        }
                        anchorIndex++
                    }
                }
            }
        }
        return nonMaximumSuppression(candidates, nmsThreshold)
    }

    private fun nonMaximumSuppression(
        detections: List<Detection>,
        threshold: Float
    ): List<Detection> {
        val pending = detections.sortedByDescending { it.score }.toMutableList()
        val kept = ArrayList<Detection>()
        while (pending.isNotEmpty()) {
            val best = pending.removeAt(0)
            kept += best
            val iterator = pending.iterator()
            while (iterator.hasNext()) {
                if (intersectionOverUnion(best.box, iterator.next().box) > threshold) {
                    iterator.remove()
                }
            }
        }
        return kept
    }

    private fun intersectionOverUnion(a: FloatArray, b: FloatArray): Float {
        val left = max(a[0], b[0])
        val top = max(a[1], b[1])
        val right = min(a[2], b[2])
        val bottom = min(a[3], b[3])
        val intersection = max(0f, right - left) * max(0f, bottom - top)
        val areaA = max(0f, a[2] - a[0]) * max(0f, a[3] - a[1])
        val areaB = max(0f, b[2] - b[0]) * max(0f, b[3] - b[1])
        val union = areaA + areaB - intersection
        return if (union > 0f) intersection / union else 0f
    }
}
