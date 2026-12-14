package com.example.yolo11

data class Detection(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float,
    val classId: Int,
    val label: String
) {
    fun iou(other: Detection): Float {
        val left = maxOf(this.left, other.left)
        val top = maxOf(this.top, other.top)
        val right = minOf(this.right, other.right)
        val bottom = minOf(this.bottom, other.bottom)
        val intersection = maxOf(0f, right - left) * maxOf(0f, bottom - top)
        val union = area() + other.area() - intersection
        return if (union <= 0f) 0f else intersection / union
    }

    private fun area() = maxOf(0f, right - left) * maxOf(0f, bottom - top)
}
