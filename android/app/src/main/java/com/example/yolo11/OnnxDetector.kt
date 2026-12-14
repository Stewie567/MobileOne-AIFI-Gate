package com.example.yolo11

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import kotlin.system.measureNanoTime

data class TimedDetection(val detections: List<Detection>, val pipelineNs: Long, val inferenceNs: Long)

class OnnxDetector(private val context: Context, private val threads: Int? = null) : AutoCloseable {
    private val environment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var spec: ModelSpec? = null

    @Synchronized
    fun load(model: ModelSpec) {
        if (model == spec && session != null) return
        closeSession()
        val modelFile = File(context.cacheDir, model.assetName)
        // Refresh the asset on load so an app update cannot reuse old cached weights.
        context.assets.open("models/${model.assetName}").use { input ->
            FileOutputStream(modelFile).use { input.copyTo(it) }
        }
        OrtSession.SessionOptions().use { options ->
            threads?.let { options.setIntraOpNumThreads(it); options.setInterOpNumThreads(1) }
            session = environment.createSession(modelFile.absolutePath, options)
        }
        spec = model
    }

    @Synchronized
    fun detect(bitmap: Bitmap, confidence: Float, nms: Float): List<Detection> =
        detectTimed(bitmap, confidence, nms).detections

    @Synchronized
    fun detectTimed(bitmap: Bitmap, confidence: Float, nms: Float, maxDetections: Int = Int.MAX_VALUE): TimedDetection {
        val started = System.nanoTime()
        val activeSession = checkNotNull(session) { "Model is not loaded" }
        val activeSpec = checkNotNull(spec) { "Model is not loaded" }
        val prepared = ImagePreprocessor.prepare(bitmap)
        OnnxTensor.createTensor(environment, prepared.input, longArrayOf(1, 3, 640, 640)).use { input ->
            val inputs = mapOf(activeSession.inputNames.first() to input)
            lateinit var outputs: OrtSession.Result
            val inferenceNs = measureNanoTime { outputs = activeSession.run(inputs) }
            outputs.use { result ->
                val output = result[0].value
                val raw = when (activeSpec.outputFormat) {
                    OutputFormat.END_TO_END -> {
                        @Suppress("UNCHECKED_CAST")
                        DetectionParser.parseEndToEnd((output as Array<Array<FloatArray>>)[0], activeSpec.labels, confidence)
                    }
                    OutputFormat.RAW_CLASS_SCORES -> {
                        @Suppress("UNCHECKED_CAST")
                        DetectionParser.parseRawScores((output as Array<Array<FloatArray>>)[0], activeSpec.labels, confidence, nms)
                    }
                }
                val mapped = raw.sortedByDescending { it.score }.take(maxDetections)
                    .map { ImagePreprocessor.mapToSource(it, prepared.transform, bitmap.width, bitmap.height) }
                return TimedDetection(mapped, System.nanoTime() - started, inferenceNs)
            }
        }
    }

    private fun closeSession() { session?.close(); session = null; spec = null }
    @Synchronized override fun close() = closeSession()
}
