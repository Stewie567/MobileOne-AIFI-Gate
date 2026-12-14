package com.example.yolo11

import android.net.Uri
import java.io.File
import java.io.InputStream
import java.nio.charset.Charset
import java.util.Locale
import java.util.UUID
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.CRC32
import java.util.zip.ZipEntry
import java.util.zip.ZipException
import java.util.zip.ZipFile

class ImportedBenchmarkZip(val directory: File, val sources: List<BenchmarkSource>, val skippedFiles: Int) : AutoCloseable {
    override fun close() { directory.deleteRecursively() }
}

/** Extract into generated filenames, never paths supplied by an archive. */
class BenchmarkZipImporter(
    private val root: File,
    private val maxArchiveBytes: Long = 4L * 1024 * 1024 * 1024,
    private val maxExpandedBytes: Long = 8L * 1024 * 1024 * 1024,
    private val maxImageBytes: Long = 128L * 1024 * 1024,
    private val maxImages: Int = 20_000
) {
    fun import(input: InputStream, cancelled: AtomicBoolean, progress: (String) -> Unit): ImportedBenchmarkZip {
        root.mkdirs()
        val directory = File(root, UUID.randomUUID().toString())
        check(directory.mkdir()) { "无法创建导入目录，请检查剩余空间" }
        fun checkCancelled() { if (cancelled.get()) throw CancellationException("已取消 ZIP 导入") }
        try {
            val archive = File(directory, "source.zip")
            val buffer = ByteArray(65536)
            var archiveBytes = 0L
            archive.outputStream().buffered().use { output ->
                while (true) {
                    checkCancelled()
                    val count = input.read(buffer)
                    if (count < 0) break
                    archiveBytes += count
                    require(archiveBytes <= maxArchiveBytes) { "ZIP 超出允许大小（最多 4 GiB）" }
                    output.write(buffer, 0, count)
                }
            }
            val entries = mutableListOf<Pair<String, ZipEntry>>()
            var skipped = 0
            openZip(archive).use { zip ->
                require(zip.size() <= 100_000) { "ZIP 中的文件条目过多" }
                val enumeration = zip.entries()
                val names = mutableSetOf<String>()
                while (enumeration.hasMoreElements()) {
                    checkCancelled()
                    val entry = enumeration.nextElement()
                    val path = entry.name.replace('\\', '/')
                    require(!path.startsWith('/') && ':' !in path && '\u0000' !in path && path.split('/').none { it == ".." }) { "ZIP 含无效路径：${entry.name}" }
                    if (entry.isDirectory) continue
                    val filename = path.substringAfterLast('/')
                    if ("__MACOSX" in path.split('/') || filename.startsWith("._") || filename == ".DS_Store") { skipped++; continue }
                    val extension = filename.substringAfterLast('.', "").lowercase(Locale.ROOT)
                    require(extension !in setOf("tif", "tiff", "heic", "heif", "gif", "avif")) { "暂不支持 $filename，请先转成 JPG、PNG、BMP 或 WebP" }
                    if (extension !in setOf("jpg", "jpeg", "png", "bmp", "webp")) { skipped++; continue }
                    require(filename.isNotBlank()) { "ZIP 内图片文件名为空" }
                    // The desktop evaluator matches YOLO labels by stem on Windows.
                    val stem = filename.substringBeforeLast('.').lowercase(Locale.ROOT)
                    require(names.add(stem)) { "ZIP 内存在同名或同主文件名图片：$filename。请重命名后导入，以便匹配标注。" }
                    require(entries.size < maxImages) { "图片数量超出限制（最多 $maxImages 张）" }
                    require(entry.size <= maxImageBytes) { "单张图片文件过大：$filename" }
                    entries += filename to entry
                }
                require(entries.isNotEmpty()) { "ZIP 中没有 JPG、PNG、BMP 或 WebP 图片" }
                var totalBytes = 0L
                val sources = entries.sortedBy { it.second.name }.mapIndexed { index, (filename, entry) ->
                    checkCancelled()
                    progress("正在导入 ZIP：${index + 1} / ${entries.size}\n$filename")
                    val file = File(directory, "$index.${filename.substringAfterLast('.').lowercase(Locale.ROOT)}")
                    var copied = 0L
                    val crc = CRC32()
                    zip.getInputStream(entry).use { source ->
                        file.outputStream().buffered().use { output ->
                            while (true) {
                                checkCancelled()
                                val count = source.read(buffer)
                                if (count < 0) break
                                copied += count
                                totalBytes += count
                                require(copied <= maxImageBytes && totalBytes <= maxExpandedBytes) { "解压后图片大小超出限制" }
                                output.write(buffer, 0, count)
                                crc.update(buffer, 0, count)
                            }
                        }
                    }
                    require((entry.size < 0 || copied == entry.size) && (entry.crc < 0 || crc.value == entry.crc)) { "ZIP 图片校验失败：$filename，请重新压缩" }
                    BenchmarkSource(Uri.fromFile(file), filename)
                }
                checkCancelled()
                // The extracted images remain available for model switches in this page.
                return ImportedBenchmarkZip(directory, sources, skipped)
            }
        } catch (error: Exception) {
            directory.deleteRecursively()
            throw error
        } finally {
            File(directory, "source.zip").delete()
        }
    }

    private fun openZip(file: File): ZipFile = try {
        ZipFile(file, Charsets.UTF_8)
    } catch (_: IllegalArgumentException) {
        ZipFile(file, Charset.forName("GB18030"))
    } catch (_: ZipException) {
        // Older Windows archivers may use GBK filenames without the UTF-8 flag.
        ZipFile(file, Charset.forName("GB18030"))
    }
}
