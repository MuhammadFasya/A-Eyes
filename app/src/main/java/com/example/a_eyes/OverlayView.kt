package com.example.a_eyes

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import java.util.Locale

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private var results: List<Yolov8Detector.Prediction> = listOf()

    // Preallocated RectF to avoid allocations during onDraw
    private val mappedRect = RectF()

    private val boxPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 6.0f
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 42.0f
        style = Paint.Style.FILL
    }

    private val bgPaint = Paint().apply {
        color = Color.BLACK
        style = Paint.Style.FILL
        alpha = 160
    }

    fun setResults(newResults: List<Yolov8Detector.Prediction>) {
        results = newResults
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val scaleX = width.toFloat() / 640f
        val scaleY = height.toFloat() / 640f

        for (prediction in results) {
            val box = prediction.boundingBox

            // Reuse preallocated RectF
            mappedRect.set(
                box.left * scaleX,
                box.top * scaleY,
                box.right * scaleX,
                box.bottom * scaleY
            )

            canvas.drawRect(mappedRect, boxPaint)

            // Use explicit Locale to avoid default locale bugs
            val persentaseAkurasi = String.format(Locale.US, "%.2f%%", prediction.score * 100)
            val teksTampilan = "${prediction.label} ($persentaseAkurasi) | ${prediction.inferenceTime}ms"

            // Draw background behind text
            val textWidth = textPaint.measureText(teksTampilan)
            val textHeight = textPaint.textSize
            canvas.drawRect(
                mappedRect.left,
                mappedRect.top - textHeight - 16f,
                mappedRect.left + textWidth + 8f,
                mappedRect.top - 4f,
                bgPaint
            )
            canvas.drawText(teksTampilan, mappedRect.left + 4f, mappedRect.top - 14f, textPaint)
        }
    }
}
