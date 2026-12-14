package com.example.yolo11

import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream

object YuvToRgbConverter {
    fun toBitmap(image: ImageProxy): Bitmap {
        val nv21 = ByteArray(image.width * image.height * 3 / 2)
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer
        copyPlane(yBuffer, image.planes[0].rowStride, image.planes[0].pixelStride, image.width, image.height, nv21, 0, 1)
        copyPlane(vBuffer, image.planes[2].rowStride, image.planes[2].pixelStride, image.width / 2, image.height / 2, nv21, image.width * image.height, 2)
        copyPlane(uBuffer, image.planes[1].rowStride, image.planes[1].pixelStride, image.width / 2, image.height / 2, nv21, image.width * image.height + 1, 2)
        val stream = ByteArrayOutputStream()
        YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null).compressToJpeg(Rect(0, 0, image.width, image.height), 90, stream)
        return android.graphics.BitmapFactory.decodeByteArray(stream.toByteArray(), 0, stream.size())
    }

    private fun copyPlane(buffer: java.nio.ByteBuffer, rowStride: Int, pixelStride: Int, width: Int, height: Int, output: ByteArray, offset: Int, outputStride: Int) {
        val duplicate = buffer.duplicate()
        for (row in 0 until height) for (col in 0 until width) output[offset + (row * width + col) * outputStride] = duplicate.get(row * rowStride + col * pixelStride)
    }
}
