package com.example.yolo11

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import ai.onnxruntime.OrtEnvironment
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class BenchmarkSource(val uri: Uri, val name: String)
data class BenchmarkResult(val archive: File, val summary: JSONObject)

class BenchmarkRunner(private val context: Context) {
    private fun decode(source: BenchmarkSource): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(source.uri).use { stream ->
            requireNotNull(stream) { "无法读取图片" }
            BitmapFactory.decodeStream(stream, null, bounds)
        }
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "无效或不支持的图片" }
        require(bounds.outWidth.toLong() * bounds.outHeight <= 24_000_000L) { "图片超过 2400 万像素，请先缩小" }
        return context.contentResolver.openInputStream(source.uri).use { stream ->
            requireNotNull(stream) { "无法读取图片" }
            BitmapFactory.decodeStream(stream, null, BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 })
                ?: throw IOException("图片解码失败")
        }
    }

    fun run(model: ModelSpec, sources: List<BenchmarkSource>, config: BenchmarkConfig,
            cancelled: AtomicBoolean, progress: (String) -> Unit): BenchmarkResult {
        require(sources.isNotEmpty())
        require(sources.map { it.name }.distinct().size == sources.size) { "存在同名图片，请先重命名以便与标注唯一对应" }
        val runId = "benchmark_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(8)}"
        val directory = File(context.filesDir, "benchmarks/$runId").apply { mkdirs() }
        val predictions = File(directory, "predictions.jsonl")
        val csv = File(directory, "detections.csv")
        val timings = File(directory, "timings.csv")
        val pipeline = mutableListOf<Long>()
        val inference = mutableListOf<Long>()
        val perRepeat = List(config.repeats) { mutableListOf<Long>() }
        val perRepeatInference = List(config.repeats) { mutableListOf<Long>() }
        val completedRepeats = mutableListOf<Int>()
        var successes = 0
        var failures = 0
        var attempts = 0
        var warmupDone = 0
        var fatal: String? = null
        val startedMs = System.currentTimeMillis()
        val labels = JSONArray(model.labels)
        val summary = JSONObject().put("schema_version", 1).put("run_id", runId)
            .put("started_at_unix_ms", startedMs).put("model_asset", model.assetName).put("model_name", model.displayName)
            .put("quantization_profile", model.precisionProfile).put("quantization_scope", model.precisionNote)
            .put("labels", labels).put("class_id_base", 0).put("selected_images", sources.size)
            .put("input_shape", JSONArray(listOf(1, 3, 640, 640)))
            .put("confidence_threshold", config.confidence.toDouble()).put("nms_iou_threshold", config.nms.toDouble())
            .put("max_detections", 300).put("warmup_requested", config.warmup).put("repeats_requested", config.repeats)
            .put("intra_op_threads", config.threads).put("inter_op_threads", 1).put("execution_provider", "CPUExecutionProvider")
            .put("onnxruntime_version", OrtEnvironment.getEnvironment().version)
            .put("app_version", context.packageManager.getPackageInfo(context.packageName, 0).versionName)
            .put("device", JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
                .put("hardware", Build.HARDWARE).put("android_release", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT)
                .put("soc_model", if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "unavailable")
                .put("abis", JSONArray(Build.SUPPORTED_ABIS.toList())))
            .put("coordinate_system", "xyxy pixels in original encoded image; EXIF orientation not applied")
            .put("timing_scope", "pipeline: bitmap preprocessing + tensor creation + session.run + output decoding + NMS + coordinate mapping; inference: session.run only; excludes model load, warmup, image I/O/decode, rendering and export")
            .put("prediction_pass", 1)
        context.assets.open("models/${model.assetName}").use { input ->
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(65536)
            while (true) { val count = input.read(buffer); if (count < 0) break; digest.update(buffer, 0, count) }
            summary.put("model_sha256", digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) })
        }
        predictions.bufferedWriter().use { jsonWriter ->
            csv.bufferedWriter().use { csvWriter ->
                timings.bufferedWriter().use { timingWriter ->
                    csvWriter.appendLine("image_id,file_name,width,height,class_id,label,confidence,xmin,ymin,xmax,ymax")
                    timingWriter.appendLine("repeat,image_id,file_name,status,pipeline_ns,inference_ns,error")
                    try {
                        OnnxDetector(context, config.threads).use { detector ->
                            progress("正在加载 ${model.displayName}…")
                            detector.load(model)
                            if (config.warmup > 0 && !cancelled.get()) {
                                var warm: Bitmap? = null
                                for (source in sources) {
                                    if (cancelled.get()) break
                                    try { warm = decode(source); break } catch (_: Exception) { /* formal pass records failures */ }
                                }
                                warm?.let { bitmap ->
                                    try {
                                        for (i in 1..config.warmup) {
                                            if (cancelled.get()) break
                                            detector.detectTimed(bitmap, config.confidence, config.nms, 300)
                                            warmupDone++
                                            progress("预热 $warmupDone / ${config.warmup}（不计入 FPS）")
                                        }
                                    } finally { bitmap.recycle() }
                                }
                            }
                            outer@ for (repeat in 1..config.repeats) {
                                val failuresBefore = failures
                                for ((index, source) in sources.withIndex()) {
                                    if (cancelled.get()) break@outer
                                    val id = index + 1
                                    val record = JSONObject().put("image_id", id).put("file_name", source.name)
                                    val bitmap = try { decode(source) } catch (error: Exception) {
                                        attempts++
                                        failures++
                                        val message = error.message ?: error.javaClass.simpleName
                                        if (repeat == 1) jsonWriter.appendLine(record.put("status", "error").put("error", message).toString())
                                        timingWriter.appendLine(listOf(repeat, id, source.name, "error", "", "", message).joinToString(",") { quote(it) })
                                        progress("第 $repeat / ${config.repeats} 轮：$id / ${sources.size}，读取失败 ${source.name}")
                                        continue
                                    }
                                    try {
                                        val result = detector.detectTimed(bitmap, config.confidence, config.nms, 300)
                                        pipeline += result.pipelineNs
                                        inference += result.inferenceNs
                                        perRepeat[repeat - 1] += result.pipelineNs
                                        perRepeatInference[repeat - 1] += result.inferenceNs
                                        attempts++
                                        if (repeat == 1) {
                                            successes++
                                            val boxes = JSONArray()
                                            for (d in result.detections) {
                                                require(listOf(d.left, d.top, d.right, d.bottom, d.score).all { it.isFinite() }) { "模型输出包含非有限数值" }
                                                boxes.put(JSONObject().put("class_id", d.classId).put("label", d.label).put("confidence", d.score.toDouble())
                                                    .put("bbox_xyxy", JSONArray(listOf(d.left.toDouble(), d.top.toDouble(), d.right.toDouble(), d.bottom.toDouble()))))
                                                csvWriter.appendLine(listOf(id, source.name, bitmap.width, bitmap.height, d.classId, d.label, d.score,
                                                    d.left, d.top, d.right, d.bottom).joinToString(",") { quote(it) })
                                            }
                                            jsonWriter.appendLine(record.put("status", "ok").put("width", bitmap.width).put("height", bitmap.height)
                                                .put("detections", boxes).toString())
                                        }
                                        timingWriter.appendLine(listOf(repeat, id, source.name, "ok", result.pipelineNs, result.inferenceNs, "").joinToString(",") { quote(it) })
                                        progress("第 $repeat / ${config.repeats} 轮：$id / ${sources.size}\n${source.name}\n检测 ${result.detections.size} 个目标")
                                    } finally { bitmap.recycle() }
                                }
                                if (failures == failuresBefore && perRepeat[repeat - 1].size == sources.size) completedRepeats += repeat
                            }
                        }
                    } catch (error: Exception) { fatal = error.message ?: error.javaClass.simpleName }
                    catch (_: OutOfMemoryError) { fatal = "内存不足，请缩小图片或减少其他应用占用" }
                }
            }
        }
        val complete = !cancelled.get() && fatal == null && attempts == sources.size * config.repeats && failures == 0
        summary.put("status", if (cancelled.get()) "cancelled" else if (fatal != null) "failed" else if (failures > 0) "completed_with_errors" else "completed")
            .put("complete", complete).put("fatal_error", fatal ?: JSONObject.NULL).put("warmup_completed", warmupDone)
            .put("prediction_images_ok", successes).put("failed_attempts", failures).put("attempted_samples", attempts)
            .put("measured_samples", pipeline.size).put("pipeline", statsJson(BenchmarkStats.from(pipeline)))
            .put("inference", statsJson(BenchmarkStats.from(inference)))
            .put("per_repeat_pipeline", JSONArray(perRepeat.map { statsJson(BenchmarkStats.from(it)) }))
            .put("per_repeat_inference", JSONArray(perRepeatInference.map { statsJson(BenchmarkStats.from(it)) }))
            .put("repeat_statistics", JSONObject()
                .put("unit", "complete error-free dataset pass")
                .put("std_ddof", 1).put("completed_repeat_ids", JSONArray(completedRepeats))
                .put("excluded_repeats", config.repeats - completedRepeats.size)
                .put("pipeline", repeatStatsJson(BenchmarkRepeatStats.from(completedRepeats.map { BenchmarkStats.from(perRepeat[it - 1]) })))
                .put("inference", repeatStatsJson(BenchmarkRepeatStats.from(completedRepeats.map { BenchmarkStats.from(perRepeatInference[it - 1]) }))))
            .put("finished_at_unix_ms", System.currentTimeMillis())
        File(directory, "summary.json").writeText(summary.toString(2))
        File(directory, "timing_results.txt").writeText(
            "${model.displayName}\nstatus=${summary.getString("status")}, complete=$complete\n\n" +
                BenchmarkTimingDisplay.format(summary))
        File(directory, "README.txt").writeText("""
            predictions.jsonl: one JSON record per selected image in pass 1, including empty detections or read errors.
            image_id: 1-based selection index. class_id: 0-based index into summary.json labels.
            bbox_xyxy: xmin,ymin,xmax,ymax in original encoded image pixels. EXIF orientation is not applied.
            detections.csv: one row per detected object; use predictions.jsonl to include images with no detections.
            timings.csv: per-image timing for every measured repeat, in nanoseconds. Excludes warmup and image decoding.
            summary.json: configuration, device, model SHA256, completeness, timing aggregates and per-repeat statistics.
            timing_results.txt: human-readable timing results, using mean±std for multi-pass runs.
            pipeline FPS = successful measured samples * 1e9 / sum(pipeline_ns), not mean of per-image FPS.
            inference FPS measures session.run only. Neither value is live camera FPS.
            repeat_statistics: arithmetic mean and sample standard deviation (ddof=1) across complete error-free passes only.
            FPS is calculated separately for each pass before mean/std aggregation; mean_ms aggregates each pass's mean latency.
            std is null with fewer than two complete passes; mean is null with no complete passes. UI uses two decimal places.
            per_repeat_pipeline and per_repeat_inference include all requested passes (including partial/empty passes).
            completed_repeat_ids are 1-based and identify the passes included in repeat_statistics.
            Repeated passes contribute to timing only, not duplicate predictions for mAP.
            Do not treat a cancelled/failed/incomplete run as a complete test-set evaluation.
            Match file_name with the original ground truth. No ground truth or source images are included.
        """.trimIndent())
        progress("正在整理导出文件…")
        val temporary = File(directory.parentFile, "$runId.zip.tmp")
        ZipOutputStream(temporary.outputStream().buffered()).use { zip ->
            for (file in listOf(predictions, csv, timings, File(directory, "summary.json"), File(directory, "timing_results.txt"), File(directory, "README.txt"))) {
                zip.putNextEntry(ZipEntry(file.name))
                file.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
            }
        }
        val archive = File(directory.parentFile, "$runId.zip")
        check(temporary.renameTo(archive)) { "保存结果失败" }
        return BenchmarkResult(archive, summary)
    }

    companion object {
        private fun repeatStatsJson(stats: BenchmarkRepeatStats): JSONObject {
            fun metric(value: BenchmarkMeanStd) = JSONObject().put("mean", value.mean ?: JSONObject.NULL)
                .put("std", value.std ?: JSONObject.NULL).put("display", value.display())
            return JSONObject().put("repeats", stats.count).put("fps", metric(stats.fps))
                .put("mean_ms", metric(stats.meanMs)).put("p95_ms", metric(stats.p95Ms))
        }
        private fun quote(value: Any) = "\"${value.toString().replace("\"", "\"\"")}\""
        private fun statsJson(stats: BenchmarkStats) = JSONObject().put("samples", stats.count).put("total_ns", stats.totalNs)
            .put("mean_ms", stats.meanMs).put("p50_ms", stats.p50Ms).put("p95_ms", stats.p95Ms).put("fps", stats.fps)
    }
}
