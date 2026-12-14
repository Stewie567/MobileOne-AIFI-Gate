package com.example.yolo11

object DetectionParser {
    fun parseEndToEnd(rows: Array<FloatArray>, labels: List<String>, confidence: Float): List<Detection> = rows.mapNotNull { row ->
        if (row.size < 6 || row[4] < confidence) null else {
            val classId = row[5].toInt()
            if (classId !in labels.indices) null else Detection(row[0], row[1], row[2], row[3], row[4], classId, labels[classId])
        }
    }

    fun parseRawScores(channels: Array<FloatArray>, labels: List<String>, confidence: Float, nms: Float): List<Detection> {
        require(channels.size >= 4 + labels.size) { "Unexpected raw model output" }
        val candidates = mutableListOf<Detection>()
        for (i in channels[0].indices) {
            var classId = 0
            var best = Float.NEGATIVE_INFINITY
            for (id in labels.indices) if (channels[4 + id][i] > best) { best = channels[4 + id][i]; classId = id }
            if (best >= confidence) {
                val cx = channels[0][i]; val cy = channels[1][i]
                val width = channels[2][i]; val height = channels[3][i]
                candidates += Detection(cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2, best, classId, labels[classId])
            }
        }
        return classAwareNms(candidates, nms)
    }

    fun classAwareNms(candidates: List<Detection>, threshold: Float): List<Detection> {
        val kept = mutableListOf<Detection>()
        candidates.groupBy { it.classId }.values.forEach { group ->
            val remaining = group.sortedByDescending { it.score }.toMutableList()
            while (remaining.isNotEmpty()) {
                val best = remaining.removeAt(0)
                kept += best
                remaining.removeAll { best.iou(it) >= threshold }
            }
        }
        return kept.sortedByDescending { it.score }
    }
}
