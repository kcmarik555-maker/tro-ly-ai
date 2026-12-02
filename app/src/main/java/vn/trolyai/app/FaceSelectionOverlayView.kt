package vn.trolyai.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import kotlin.math.min

/**
 * Image preview with numbered, tappable SCRFD face boxes.
 *
 * Coordinates in candidates are always original-image pixels. The view fits
 * the image inside its bounds and applies the exact same transform to boxes
 * and touch hit-testing, so portrait/landscape previews remain aligned.
 */
internal class FaceSelectionOverlayView(context: Context) : View(context) {
    private val imagePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 30f
        style = Paint.Style.FILL
        typeface = android.graphics.Typeface.create(
            android.graphics.Typeface.DEFAULT, android.graphics.Typeface.BOLD
        )
    }
    private val labelBackgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(20, 105, 220)
        style = Paint.Style.FILL
    }
    private val imageRect = RectF()
    private var bitmap: Bitmap? = null
    private var sourceWidth = 0
    private var sourceHeight = 0
    private var faces: List<FaceSelectionModel.Candidate> = emptyList()
    private var selectedId: Int? = null
    private var onFaceSelected: ((Int) -> Unit)? = null

    fun setImage(bitmap: Bitmap) {
        this.bitmap = bitmap
        setImageSize(bitmap.width, bitmap.height)
    }

    fun setImageSize(width: Int, height: Int) {
        require(width > 0 && height > 0)
        sourceWidth = width
        sourceHeight = height
        invalidate()
    }

    fun setFaces(
        candidates: List<FaceSelectionModel.Candidate>,
        selectedFaceId: Int? = null,
        listener: ((Int) -> Unit)? = null
    ) {
        faces = candidates.toList()
        selectedId = selectedFaceId
        onFaceSelected = listener
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (sourceWidth <= 0 || sourceHeight <= 0 || width <= 0 || height <= 0) return
        val scale = min(width.toFloat() / sourceWidth, height.toFloat() / sourceHeight)
        val drawnWidth = sourceWidth * scale
        val drawnHeight = sourceHeight * scale
        val left = (width - drawnWidth) / 2f
        val top = (height - drawnHeight) / 2f
        imageRect.set(left, top, left + drawnWidth, top + drawnHeight)
        bitmap?.let { canvas.drawBitmap(it, null, imageRect, imagePaint) }

        faces.forEach { face ->
            val b = face.box
            val rect = RectF(
                left + b[0] * scale,
                top + b[1] * scale,
                left + b[2] * scale,
                top + b[3] * scale
            )
            val selected = face.id == selectedId
            boxPaint.color = if (selected) Color.rgb(40, 220, 125) else Color.rgb(255, 190, 40)
            boxPaint.strokeWidth = if (selected) 6f else 3f
            canvas.drawRect(rect, boxPaint)

            val label = face.id.toString()
            val textWidth = labelPaint.measureText(label)
            val labelHeight = labelPaint.textSize + 12f
            val labelRect = RectF(
                rect.left,
                (rect.top - labelHeight).coerceAtLeast(imageRect.top),
                rect.left + textWidth + 20f,
                (rect.top - labelHeight).coerceAtLeast(imageRect.top) + labelHeight
            )
            canvas.drawRoundRect(labelRect, 8f, 8f, labelBackgroundPaint)
            canvas.drawText(label, labelRect.left + 10f, labelRect.bottom - 8f, labelPaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action != MotionEvent.ACTION_UP ||
            sourceWidth <= 0 || sourceHeight <= 0 || imageRect.isEmpty) return true
        if (!imageRect.contains(event.x, event.y)) return true
        val scaleX = imageRect.width() / sourceWidth
        val scaleY = imageRect.height() / sourceHeight
        val x = (event.x - imageRect.left) / scaleX
        val y = (event.y - imageRect.top) / scaleY
        val hit = faces.asReversed().firstOrNull { face ->
            val b = face.box
            x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]
        }
        if (hit != null) {
            selectedId = hit.id
            onFaceSelected?.invoke(hit.id)
            invalidate()
        }
        return true
    }
}
