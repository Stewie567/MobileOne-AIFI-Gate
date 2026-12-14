package com.example.yolo11

object CoordinateMapper {
    fun mapToSource(detection: Detection, transform: Letterbox, sourceWidth: Int, sourceHeight: Int): Detection {
        fun x(value: Float) = ((value - transform.padX) / transform.scale).coerceIn(0f, sourceWidth.toFloat())
        fun y(value: Float) = ((value - transform.padY) / transform.scale).coerceIn(0f, sourceHeight.toFloat())
        return detection.copy(left = x(detection.left), top = y(detection.top), right = x(detection.right), bottom = y(detection.bottom))
    }
}
