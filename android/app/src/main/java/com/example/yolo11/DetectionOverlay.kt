package com.example.yolo11

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

class DetectionOverlay @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 5f; color = Color.rgb(0, 230, 118) }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 34f }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(0, 150, 70) }
    private var detections: List<Detection> = emptyList()
    private var imageWidth = 1
    private var imageHeight = 1
    private var centerCrop = true

    fun setResults(results: List<Detection>, width: Int, height: Int, crop: Boolean) {
        detections = results; imageWidth = width; imageHeight = height; centerCrop = crop; invalidate()
    }

    fun clear() = setResults(emptyList(), 1, 1, centerCrop)

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val scale = if (centerCrop) max(width / imageWidth.toFloat(), height / imageHeight.toFloat()) else min(width / imageWidth.toFloat(), height / imageHeight.toFloat())
        val offsetX = (width - imageWidth * scale) / 2f
        val offsetY = (height - imageHeight * scale) / 2f
        for (detection in detections) {
            val rect = RectF(detection.left * scale + offsetX, detection.top * scale + offsetY, detection.right * scale + offsetX, detection.bottom * scale + offsetY)
            canvas.drawRect(rect, boxPaint)
            val text = "${detection.label} ${"%.2f".format(detection.score)}"
            val textWidth = textPaint.measureText(text)
            val top = max(0f, rect.top - 42f)
            canvas.drawRect(rect.left, top, rect.left + textWidth + 14f, top + 42f, labelPaint)
            canvas.drawText(text, rect.left + 7f, top + 32f, textPaint)
        }
    }
}
