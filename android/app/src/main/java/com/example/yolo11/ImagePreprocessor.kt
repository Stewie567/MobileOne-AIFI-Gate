package com.example.yolo11

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import java.nio.FloatBuffer

data class Letterbox(val scale: Float, val padX: Float, val padY: Float)

data class PreparedImage(val input: FloatBuffer, val transform: Letterbox)

object ImagePreprocessor {
    const val SIZE = 640

    fun prepare(source: Bitmap): PreparedImage {
        val scale = minOf(SIZE.toFloat() / source.width, SIZE.toFloat() / source.height)
        val drawWidth = source.width * scale
        val drawHeight = source.height * scale
        val padX = (SIZE - drawWidth) / 2f
        val padY = (SIZE - drawHeight) / 2f
        val canvasBitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        Canvas(canvasBitmap).apply {
            drawColor(Color.rgb(114, 114, 114))
            drawBitmap(source, null, android.graphics.RectF(padX, padY, padX + drawWidth, padY + drawHeight), Paint(Paint.FILTER_BITMAP_FLAG))
        }
        val pixels = IntArray(SIZE * SIZE)
        canvasBitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        val values = FloatArray(3 * SIZE * SIZE)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            values[i] = ((pixel shr 16) and 0xFF) / 255f
            values[SIZE * SIZE + i] = ((pixel shr 8) and 0xFF) / 255f
            values[2 * SIZE * SIZE + i] = (pixel and 0xFF) / 255f
        }
        canvasBitmap.recycle()
        return PreparedImage(FloatBuffer.wrap(values), Letterbox(scale, padX, padY))
    }

    fun mapToSource(detection: Detection, transform: Letterbox, sourceWidth: Int, sourceHeight: Int): Detection {
        return CoordinateMapper.mapToSource(detection, transform, sourceWidth, sourceHeight)
    }
}
