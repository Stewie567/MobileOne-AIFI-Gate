package com.example.yolo11

import kotlin.math.ceil
import kotlin.math.sqrt
import java.util.Locale

data class BenchmarkMeanStd(val mean: Double?, val std: Double?) {
    fun display(): String = if (mean == null) "—" else
        String.format(Locale.US, "%.2f±%s", mean, std?.let { String.format(Locale.US, "%.2f", it) } ?: "—")

    companion object {
        fun from(values: List<Double>): BenchmarkMeanStd {
            require(values.all { it.isFinite() })
            if (values.isEmpty()) return BenchmarkMeanStd(null, null)
            val mean = values.average()
            val std = if (values.size > 1) sqrt(values.sumOf { (it - mean) * (it - mean) } / (values.size - 1)) else null
            return BenchmarkMeanStd(mean, std)
        }
    }
}

data class BenchmarkRepeatStats(val count: Int, val fps: BenchmarkMeanStd, val meanMs: BenchmarkMeanStd, val p95Ms: BenchmarkMeanStd) {
    companion object {
        fun from(rounds: List<BenchmarkStats>): BenchmarkRepeatStats {
            require(rounds.all { it.count > 0 })
            return BenchmarkRepeatStats(rounds.size, BenchmarkMeanStd.from(rounds.map { it.fps }),
                BenchmarkMeanStd.from(rounds.map { it.meanMs }), BenchmarkMeanStd.from(rounds.map { it.p95Ms }))
        }
    }
}

data class BenchmarkStats(val count: Int, val totalNs: Long, val meanMs: Double, val p50Ms: Double, val p95Ms: Double, val fps: Double) {
    companion object {
        fun from(samples: List<Long>): BenchmarkStats {
            require(samples.all { it > 0 }) { "Timings must be positive" }
            if (samples.isEmpty()) return BenchmarkStats(0, 0, 0.0, 0.0, 0.0, 0.0)
            val sorted = samples.sorted()
            val total = samples.sum()
            fun percentile(q: Double) = sorted[(ceil(q * sorted.size).toInt() - 1).coerceAtLeast(0)] / 1e6
            return BenchmarkStats(samples.size, total, total / 1e6 / samples.size, percentile(.5), percentile(.95), samples.size * 1e9 / total)
        }
    }
}

data class BenchmarkConfig(val confidence: Float = .001f, val nms: Float = .45f, val warmup: Int = 50, val repeats: Int = 1, val threads: Int = 4) {
    init {
        require(confidence.isFinite() && confidence > 0f && confidence <= 1f)
        require(nms.isFinite() && nms > 0f && nms <= 1f)
        require(warmup in 0..1000 && repeats in 1..100 && threads in 1..16)
    }
}
