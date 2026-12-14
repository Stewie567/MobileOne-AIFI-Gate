package com.example.yolo11

import android.app.Application
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.MutableLiveData
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.CancellationException

data class BenchmarkUiState(val busy: Boolean = false, val message: String = "选择测试图片后开始。", val selectedCount: Int = 0, val exportAvailable: Boolean = false, val canCancel: Boolean = false)

class BenchmarkViewModel(application: Application) : AndroidViewModel(application) {
    private val app = application
    private val executor = Executors.newSingleThreadExecutor()
    private val cancelled = AtomicBoolean(false)
    private val busy = AtomicBoolean(false)
    private val running = AtomicBoolean(false)
    private var sources = emptyList<BenchmarkSource>()
    private var importedZip: ImportedBenchmarkZip? = null
    private val preferences = app.getSharedPreferences("benchmark", 0)
    private var archive: File? = preferences.getString("last_archive", null)?.let(::File)?.takeIf { it.isFile }
    val state = MutableLiveData(BenchmarkUiState(exportAvailable = archive != null))
    var modelAsset: String? = null

    private fun publish(message: String) {
        if (message == "正在整理导出文件…") running.set(false)
        state.postValue(BenchmarkUiState(busy.get(), message, sources.size, archive != null, running.get() && !cancelled.get()))
    }

    fun select(uris: List<Uri>) {
        if (uris.isEmpty() || !busy.compareAndSet(false, true)) return
        publish("正在读取图片列表…")
        executor.execute {
            try {
                val selected = uris.distinct().map { uri ->
                    val name = app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                        if (cursor.moveToFirst()) cursor.getString(0) else null
                    } ?: throw IllegalArgumentException("无法读取原始文件名，请通过“文件”选择图片")
                    BenchmarkSource(uri, name)
                }
                require(selected.map { it.name }.distinct().size == selected.size) { "存在同名图片，请先重命名，再重新选择" }
                importedZip?.close()
                importedZip = null
                sources = selected
                busy.set(false)
                publish("已选择 ${sources.size} 张图片。可切换模型，用同一批图片重复测试。")
            } catch (error: Exception) { busy.set(false); publish("选择失败：${error.message}") }
        }
    }

    fun importZip(uri: Uri) {
        if (!busy.compareAndSet(false, true)) return
        cancelled.set(false)
        running.set(true)
        publish("正在读取 ZIP，导入时间不计入 FPS…")
        executor.execute {
            try {
                val imported = app.contentResolver.openInputStream(uri).use { input ->
                    requireNotNull(input) { "无法读取 ZIP 文件" }
                    BenchmarkZipImporter(File(app.cacheDir, "benchmark-imports")).import(input, cancelled, ::publish)
                }
                importedZip?.close()
                importedZip = imported
                sources = imported.sources
                running.set(false)
                busy.set(false)
                publish("ZIP 导入完成：${sources.size} 张图片，跳过 ${imported.skippedFiles} 个非图片/系统文件。\n可选择模型开始测试；切换模型时无需重新导入。")
            } catch (_: CancellationException) {
                running.set(false); busy.set(false); publish("已取消 ZIP 导入，原有图片选择仍保留。")
            } catch (error: Exception) {
                running.set(false); busy.set(false); publish("ZIP 导入失败：${error.message}\n请使用未加密的普通 ZIP。原有图片选择仍保留。")
            }
        }
    }

    fun start(model: ModelSpec, config: BenchmarkConfig) {
        if (sources.isEmpty() || !busy.compareAndSet(false, true)) return
        cancelled.set(false)
        running.set(true)
        val selected = sources.toList()
        publish("准备测试…")
        executor.execute {
            try {
                val result = BenchmarkRunner(app).run(model, selected, config, cancelled, ::publish)
                archive = result.archive
                preferences.edit().putString("last_archive", result.archive.absolutePath).apply()
                val s = result.summary
                val outcome = when (s.getString("status")) {
                    "completed" -> "测试完成"
                    "cancelled" -> "已停止（结果不完整）"
                    "completed_with_errors" -> "部分图片读取失败（结果不完整）"
                    else -> "测试失败（结果不完整）：${s.optString("fatal_error")}"
                }
                running.set(false)
                busy.set(false)
                publish(String.format(Locale.US,
                    "%s\n%s\n首轮成功图片：%d / %d\n计时样本：%d，失败次数：%d\n\n%s\n\n可导出 ZIP，在电脑上与标注计算 mAP。",
                    outcome, model.displayName, s.getInt("prediction_images_ok"), selected.size,
                    s.getInt("measured_samples"), s.getInt("failed_attempts"), BenchmarkTimingDisplay.format(s)))
            } catch (error: Exception) { running.set(false); busy.set(false); publish("测试失败：${error.message}。已有导出结果仍保留。") }
        }
    }

    fun cancel() { cancelled.set(true); publish("正在停止并清理当前操作…") }
    fun exportName() = archive?.name ?: "benchmark.zip"
    fun export(uri: Uri) {
        val file = archive ?: return
        if (!busy.compareAndSet(false, true)) return
        val previous = state.value?.message.orEmpty()
        publish("正在导出 ZIP…")
        executor.execute {
            try {
                app.contentResolver.openOutputStream(uri, "w").use { output ->
                    requireNotNull(output) { "无法写入所选位置" }
                    file.inputStream().use { it.copyTo(output) }
                }
                busy.set(false)
                publish("$previous\n\n导出成功：${file.name}")
            } catch (error: Exception) { busy.set(false); publish("$previous\n\n导出失败：${error.message}，可重新选择保存位置。") }
        }
    }

    override fun onCleared() {
        cancelled.set(true)
        executor.execute { importedZip?.close(); importedZip = null }
        executor.shutdown()
    }
}
