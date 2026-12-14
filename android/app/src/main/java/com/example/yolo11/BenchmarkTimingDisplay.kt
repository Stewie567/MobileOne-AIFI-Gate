package com.example.yolo11

import org.json.JSONObject
import java.util.Locale

object BenchmarkTimingDisplay {
    fun format(summary: JSONObject): String {
        if (summary.getInt("repeats_requested") > 1) {
            val repeats = summary.getJSONObject("repeat_statistics")
            val p = repeats.getJSONObject("pipeline")
            val i = repeats.getJSONObject("inference")
            val count = p.getInt("repeats")
            fun value(stats: JSONObject, key: String) = stats.getJSONObject(key).getString("display")
            return "有效完整轮数：$count / ${summary.getInt("repeats_requested")}\n" +
                "轮间均值±样本标准差（mean±std）\n" +
                "检测处理 FPS：${value(p, "fps")}\n" +
                "平均处理延迟：${value(p, "mean_ms")} ms\n" +
                "每轮 P95 处理延迟：${value(p, "p95_ms")} ms\n" +
                "纯推理 FPS：${value(i, "fps")}\n" +
                "平均纯推理延迟：${value(i, "mean_ms")} ms" +
                (if (count < 2) "\n完整轮数不足 2，标准差不可用（—）。" else "") +
                (if (count < summary.getInt("repeats_requested")) "\n未完成或有失败的轮次不参与轮间统计。" else "")
        }
        val p = summary.getJSONObject("pipeline")
        val i = summary.getJSONObject("inference")
        return String.format(Locale.US,
            "检测处理 FPS：%.2f\n平均处理延迟：%.2f ms\nP95 处理延迟：%.2f ms\n纯推理 FPS：%.2f\n平均纯推理延迟：%.2f ms\n单轮测试，标准差不可用。",
            p.getDouble("fps"), p.getDouble("mean_ms"), p.getDouble("p95_ms"), i.getDouble("fps"), i.getDouble("mean_ms"))
    }
}
