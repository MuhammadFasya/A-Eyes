package com.example.a_eyes

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import java.util.Locale

class OverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private var results: List<Yolov8Detector.Prediction> = listOf()

    // Source image dimensions (model input), used for scaling boxes to the overlay
    private var sourceWidth = 640f
    private var sourceHeight = 640f

    // Inference time to display persistently
    private var inferenceTimeMs: Long = 0L

    // Preallocated RectF to avoid allocations during onDraw
    private val mappedRect = RectF()
    private val labelRect = RectF()
    private val badgeRect = RectF()
    private val cornerPath = Path()

    // Color palette for different currency classes
    private val classColors = intArrayOf(
        0xFF4CAF50.toInt(),  // 100k - green
        0xFF2196F3.toInt(),  // 10k - blue
        0xFFFF9800.toInt(),  // 1k - orange
        0xFF9C27B0.toInt(),  // 20k - purple
        0xFFE91E63.toInt(),  // 2k - pink
        0xFF00BCD4.toInt(),  // 50k - cyan
        0xFFFF5722.toInt()   // 5k - deep orange
    )

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4.0f
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val labelBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 36f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
        style = Paint.Style.FILL
        setShadowLayer(2f, 1f, 1f, 0x80000000.toInt())
    }

    private val confidenceTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xDDFFFFFF.toInt()
        textSize = 28f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
        style = Paint.Style.FILL
    }

    // Inference time badge paints
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xCC1B1B2F.toInt()
        style = Paint.Style.FILL
    }

    private val badgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF4CAF50.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 2f
    }

    private val badgeLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xAAFFFFFF.toInt()
        textSize = 24f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
        style = Paint.Style.FILL
    }

    private val badgeValuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF4CAF50.toInt()
        textSize = 32f
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
        style = Paint.Style.FILL
    }

    private val detectionCountPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xAAFFFFFF.toInt()
        textSize = 22f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
        style = Paint.Style.FILL
    }

    fun setResults(newResults: List<Yolov8Detector.Prediction>, srcWidth: Float = 640f, srcHeight: Float = 640f) {
        results = newResults
        sourceWidth = srcWidth
        sourceHeight = srcHeight
        if (newResults.isNotEmpty()) {
            inferenceTimeMs = newResults[0].inferenceTime
        }
        invalidate()
    }

    private fun getColorForLabel(label: String): Int {
        val index = when (label) {
            "100k" -> 0
            "10k" -> 1
            "1k" -> 2
            "20k" -> 3
            "2k" -> 4
            "50k" -> 5
            "5k" -> 6
            else -> (label.hashCode() and 0x7FFFFFFF) % classColors.size
        }
        return classColors[index]
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val viewW = width.toFloat()
        val viewH = height.toFloat()

        // Calculate scaling to map from model coordinates to view coordinates
        // while maintaining aspect ratio (letterbox-aware)
        val scaleX = viewW / sourceWidth
        val scaleY = viewH / sourceHeight

        // Draw bounding boxes for each detection
        for (prediction in results) {
            val box = prediction.boundingBox
            val color = getColorForLabel(prediction.label)

            // Map box to view coordinates
            mappedRect.set(
                box.left * scaleX,
                box.top * scaleY,
                box.right * scaleX,
                box.bottom * scaleY
            )

            // Clamp to view bounds
            mappedRect.left = mappedRect.left.coerceIn(0f, viewW)
            mappedRect.top = mappedRect.top.coerceIn(0f, viewH)
            mappedRect.right = mappedRect.right.coerceIn(0f, viewW)
            mappedRect.bottom = mappedRect.bottom.coerceIn(0f, viewH)

            // --- Draw box fill (very subtle) ---
            boxFillPaint.color = color
            boxFillPaint.alpha = 20
            canvas.drawRoundRect(mappedRect, 12f, 12f, boxFillPaint)

            // --- Draw box outline ---
            boxPaint.color = color
            boxPaint.alpha = 220
            canvas.drawRoundRect(mappedRect, 12f, 12f, boxPaint)

            // --- Draw corner accents (thicker, shorter lines at corners for visual flair) ---
            drawCornerAccents(canvas, mappedRect, color)

            // --- Draw label badge ---
            val confidence = (prediction.score * 100).toInt()
            val labelText = prediction.label.uppercase()
            val confText = "${confidence}%"

            val labelW = labelTextPaint.measureText(labelText)
            val confW = confidenceTextPaint.measureText(confText)
            val totalTextW = labelW + confW + 24f  // padding between label and confidence
            val badgeH = 44f
            val badgePadH = 12f
            val badgePadV = 6f

            // Position badge above the box, or inside if too close to top
            val badgeTop: Float
            val badgeBottom: Float
            if (mappedRect.top - badgeH - badgePadV * 2 - 4f > 0) {
                badgeBottom = mappedRect.top - 4f
                badgeTop = badgeBottom - badgeH - badgePadV * 2
            } else {
                badgeTop = mappedRect.top + 4f
                badgeBottom = badgeTop + badgeH + badgePadV * 2
            }

            labelRect.set(
                mappedRect.left,
                badgeTop,
                mappedRect.left + totalTextW + badgePadH * 2,
                badgeBottom
            )

            // Badge background
            labelBgPaint.color = color
            labelBgPaint.alpha = 210
            canvas.drawRoundRect(labelRect, 8f, 8f, labelBgPaint)

            // Label text
            val textBaseline = labelRect.centerY() + labelTextPaint.textSize / 3f
            canvas.drawText(labelText, labelRect.left + badgePadH, textBaseline, labelTextPaint)

            // Confidence text (smaller, slightly dimmer)
            canvas.drawText(confText, labelRect.left + badgePadH + labelW + 8f, textBaseline, confidenceTextPaint)
        }

        // --- Draw inference time badge (always visible, top-left corner) ---
        drawInferenceTimeBadge(canvas)
    }

    /**
     * Draw decorative corner accents on the bounding box for a premium look.
     */
    private fun drawCornerAccents(canvas: Canvas, rect: RectF, color: Int) {
        val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            style = Paint.Style.STROKE
            strokeWidth = 6f
            strokeCap = Paint.Cap.ROUND
        }

        val cornerLen = minOf(30f, rect.width() * 0.15f, rect.height() * 0.15f)

        // Top-left
        canvas.drawLine(rect.left, rect.top + cornerLen, rect.left, rect.top, accentPaint)
        canvas.drawLine(rect.left, rect.top, rect.left + cornerLen, rect.top, accentPaint)
        // Top-right
        canvas.drawLine(rect.right - cornerLen, rect.top, rect.right, rect.top, accentPaint)
        canvas.drawLine(rect.right, rect.top, rect.right, rect.top + cornerLen, accentPaint)
        // Bottom-left
        canvas.drawLine(rect.left, rect.bottom - cornerLen, rect.left, rect.bottom, accentPaint)
        canvas.drawLine(rect.left, rect.bottom, rect.left + cornerLen, rect.bottom, accentPaint)
        // Bottom-right
        canvas.drawLine(rect.right - cornerLen, rect.bottom, rect.right, rect.bottom, accentPaint)
        canvas.drawLine(rect.right, rect.bottom - cornerLen, rect.right, rect.bottom, accentPaint)
    }

    /**
     * Draw a persistent inference time badge at the top-left of the screen.
     */
    private fun drawInferenceTimeBadge(canvas: Canvas) {
        val margin = 20f
        val paddingH = 16f
        val paddingV = 10f

        val labelText = "INFERENCE"
        val timeText = "${inferenceTimeMs}ms"
        val countText = "${results.size} detected"

        val labelW = badgeLabelPaint.measureText(labelText)
        val timeW = badgeValuePaint.measureText(timeText)
        val countW = detectionCountPaint.measureText(countText)

        val maxTextW = maxOf(labelW, timeW, countW)
        val badgeWidth = maxTextW + paddingH * 2
        val badgeHeight = 90f + paddingV * 2

        // Position at top-right to avoid overlapping with detection label badges
        val viewW = width.toFloat()
        badgeRect.set(viewW - margin - badgeWidth, margin, viewW - margin, margin + badgeHeight)

        // Background
        canvas.drawRoundRect(badgeRect, 12f, 12f, badgeBgPaint)
        // Border
        canvas.drawRoundRect(badgeRect, 12f, 12f, badgeBorderPaint)

        // Color the time value based on performance
        badgeValuePaint.color = when {
            inferenceTimeMs < 100 -> 0xFF4CAF50.toInt()   // Green = fast
            inferenceTimeMs < 300 -> 0xFFFFC107.toInt()   // Yellow = ok
            else -> 0xFFF44336.toInt()                     // Red = slow
        }
        badgeBorderPaint.color = badgeValuePaint.color

        // Draw texts
        val startX = badgeRect.left + paddingH
        canvas.drawText(labelText, startX, badgeRect.top + paddingV + 22f, badgeLabelPaint)
        canvas.drawText(timeText, startX, badgeRect.top + paddingV + 58f, badgeValuePaint)
        canvas.drawText(countText, startX, badgeRect.top + paddingV + 84f, detectionCountPaint)
    }
}
