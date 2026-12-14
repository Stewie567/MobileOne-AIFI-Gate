package com.example.yolo11

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Bundle
import android.view.View
import android.widget.*
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.Locale
import kotlin.system.measureNanoTime

class MainActivity : AppCompatActivity() {
    private lateinit var modelSpinner: Spinner
    private lateinit var previewView: PreviewView
    private lateinit var imageView: ImageView
    private lateinit var overlay: DetectionOverlay
    private lateinit var statusText: TextView
    private lateinit var selectImageButton: Button
    private lateinit var liveMode: RadioButton
    private lateinit var imageMode: RadioButton
    private val detector by lazy { OnnxDetector(this) }
    private val worker: ExecutorService = Executors.newSingleThreadExecutor()
    private lateinit var models: List<ModelSpec>
    @Volatile private var selectedModel: ModelSpec? = null
    @Volatile private var modelReady = false
    private var cameraProvider: ProcessCameraProvider? = null
    private var confidence = 0.25f
    private var nms = 0.45f

    private val permissionLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCameraWhenReady() else statusText.text = "Camera permission is required for live detection."
    }
    private val picker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri == null) return@registerForActivityResult
        contentResolver.openInputStream(uri)?.use { input -> BitmapFactory.decodeStream(input) }?.let(::showImage)
            ?: run { statusText.text = "Could not read the selected image." }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        findViewById<Button>(R.id.openBenchmark).setOnClickListener {
            cameraProvider?.unbindAll()
            startActivity(Intent(this, BenchmarkActivity::class.java).putExtra("model_asset", selectedModel?.assetName))
        }
        models = ModelCatalog.discover(assets.list("models") ?: emptyArray())
        if (models.isEmpty()) { statusText.text = "No registered ONNX models found."; return }
        modelSpinner.adapter = ArrayAdapter(this, R.layout.model_spinner_item, models)
        modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) = loadModel(models[position])
        }
        findViewById<RadioGroup>(R.id.modeGroup).setOnCheckedChangeListener { _, checkedId ->
            if (checkedId == R.id.liveMode) switchToLive() else switchToImage()
        }
        selectImageButton.setOnClickListener { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
        configureThresholds()
        // The checked RadioButton does not notify the listener during initial inflation.
        // Actual camera binding is deferred until onResume, when PreviewView is attached.
        switchToLive()
    }

    override fun onResume() {
        super.onResume()
        if (::liveMode.isInitialized && liveMode.isChecked) startCameraWhenReady()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        // On first launch some devices attach PreviewView before the window gets focus.
        // CameraX is bound only after focus is available; mode switches already occur in this state.
        if (hasFocus && ::liveMode.isInitialized && liveMode.isChecked) startCameraWhenReady()
    }

    private fun bindViews() {
        modelSpinner = findViewById(R.id.modelSpinner); previewView = findViewById(R.id.previewView)
        imageView = findViewById(R.id.imageView); overlay = findViewById(R.id.overlay)
        statusText = findViewById(R.id.statusText); selectImageButton = findViewById(R.id.selectImageButton)
        liveMode = findViewById(R.id.liveMode); imageMode = findViewById(R.id.imageMode)
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
    }

    private fun configureThresholds() {
        fun listener(onChange: (Float) -> Unit) = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, value: Int, fromUser: Boolean) = onChange(value / 100f)
            override fun onStartTrackingTouch(bar: SeekBar) = Unit
            override fun onStopTrackingTouch(bar: SeekBar) = Unit
        }
        findViewById<SeekBar>(R.id.confidenceSeekBar).setOnSeekBarChangeListener(listener {
            confidence = it; findViewById<TextView>(R.id.confidenceLabel).text = "Confidence: ${"%.2f".format(it)}"
        })
        findViewById<SeekBar>(R.id.nmsSeekBar).setOnSeekBarChangeListener(listener {
            nms = it; findViewById<TextView>(R.id.nmsLabel).text = "NMS: ${"%.2f".format(it)}"
        })
    }

    private fun loadModel(model: ModelSpec) {
        findViewById<TextView>(R.id.modelPrecisionNote).text = model.precisionNote
        modelReady = false; selectedModel = model; overlay.clear(); statusText.text = "Loading ${model.displayName}..."
        worker.execute {
            try {
                detector.load(model)
                runOnUiThread {
                    if (selectedModel == model) { modelReady = true; statusText.text = "Ready: ${model.displayName}" }
                }
            } catch (error: Exception) {
                runOnUiThread {
                    if (selectedModel == model) statusText.text = "Model load failed: ${error.message}"
                }
            }
        }
    }

    private fun switchToLive() {
        selectImageButton.visibility = View.GONE; imageView.visibility = View.GONE; previewView.visibility = View.VISIBLE; overlay.clear()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCameraWhenReady()
        else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun startCameraWhenReady() {
        if (!liveMode.isChecked || ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
        previewView.post {
            if (hasWindowFocus() && liveMode.isChecked && lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) startCamera()
        }
    }

    private fun switchToImage() {
        cameraProvider?.unbindAll(); previewView.visibility = View.GONE; imageView.visibility = View.VISIBLE
        selectImageButton.visibility = View.VISIBLE; overlay.clear(); statusText.text = "Choose an image to detect objects."
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (!hasWindowFocus() || !liveMode.isChecked || !lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) return@addListener
            cameraProvider = future.get()
            val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
            val analysis = ImageAnalysis.Builder().setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
            analysis.setAnalyzer(worker) { proxy -> analyzeFrame(proxy) }
            try {
                cameraProvider?.unbindAll()
                cameraProvider?.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            } catch (error: Exception) { statusText.text = "Camera start failed: ${error.message}" }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeFrame(proxy: androidx.camera.core.ImageProxy) {
        if (!modelReady || !liveMode.isChecked) { proxy.close(); return }
        val frameModel = selectedModel
        val rotation = proxy.imageInfo.rotationDegrees
        val source = try { YuvToRgbConverter.toBitmap(proxy) } finally { proxy.close() }
        val bitmap = rotate(source, rotation)
        if (bitmap !== source) source.recycle()
        try {
            var detections: List<Detection> = emptyList()
            val elapsed = measureNanoTime { detections = detector.detect(bitmap, confidence, nms) }
            runOnUiThread {
                if (liveMode.isChecked && modelReady && selectedModel == frameModel) {
                    overlay.setResults(detections, bitmap.width, bitmap.height, true)
                    statusText.text = String.format(Locale.US, "%d detections • %.2f ms • %.2f FPS",
                        detections.size, elapsed / 1_000_000.0, if (elapsed > 0) 1_000_000_000.0 / elapsed else 0.0)
                }
            }
        } catch (error: Exception) { runOnUiThread { statusText.text = "Inference failed: ${error.message}" } }
        finally { bitmap.recycle() }
    }

    private fun showImage(bitmap: Bitmap) {
        if (!modelReady) { bitmap.recycle(); statusText.text = "Wait for the model to finish loading."; return }
        val imageModel = selectedModel
        imageView.setImageBitmap(bitmap); overlay.clear(); statusText.text = "Detecting image..."
        worker.execute {
            try {
                var detections: List<Detection> = emptyList()
                val elapsed = measureNanoTime { detections = detector.detect(bitmap, confidence, nms) }
                runOnUiThread {
                    if (imageMode.isChecked && modelReady && selectedModel == imageModel) {
                        overlay.setResults(detections, bitmap.width, bitmap.height, false)
                        statusText.text = String.format(Locale.US, "%d detections • %.2f ms", detections.size, elapsed / 1_000_000.0)
                    }
                }
            } catch (error: Exception) { runOnUiThread { statusText.text = "Inference failed: ${error.message}" } }
        }
    }

    private fun rotate(bitmap: Bitmap, degrees: Int): Bitmap = if (degrees == 0) bitmap else Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(degrees.toFloat()) }, true)
    override fun onDestroy() { cameraProvider?.unbindAll(); detector.close(); worker.shutdown(); super.onDestroy() }
}
