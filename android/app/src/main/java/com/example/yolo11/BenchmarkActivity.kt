package com.example.yolo11

import android.os.Bundle
import android.view.View
import android.view.WindowManager
import android.widget.*
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.ViewModelProvider

class BenchmarkActivity : AppCompatActivity() {
    private lateinit var vm: BenchmarkViewModel
    private lateinit var models: List<ModelSpec>
    private val selectImages = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { vm.select(it) }
    private val selectZip = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> uri?.let(vm::importZip) }
    private val exportZip = registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri -> uri?.let(vm::export) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_benchmark)
        vm = ViewModelProvider(this)[BenchmarkViewModel::class.java]
        models = ModelCatalog.discover(assets.list("models") ?: emptyArray())
        val spinner = findViewById<Spinner>(R.id.benchmarkModel)
        spinner.adapter = ArrayAdapter(this, R.layout.model_spinner_item, models)
        val initial = vm.modelAsset ?: intent.getStringExtra("model_asset")
        spinner.setSelection(models.indexOfFirst { it.assetName == initial }.coerceAtLeast(0))
        spinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                vm.modelAsset = models[position].assetName
                findViewById<TextView>(R.id.benchmarkPrecisionNote).text = models[position].precisionNote
            }
        }
        findViewById<Button>(R.id.benchmarkSelect).setOnClickListener { selectImages.launch(arrayOf("image/*")) }
        findViewById<Button>(R.id.benchmarkImportZip).setOnClickListener {
            selectZip.launch(arrayOf("application/zip", "application/x-zip-compressed", "application/octet-stream"))
        }
        findViewById<Button>(R.id.benchmarkStart).setOnClickListener {
            try {
                fun value(id: Int) = findViewById<EditText>(id).text.toString().trim()
                val config = BenchmarkConfig(value(R.id.benchmarkConfidence).toFloat(), value(R.id.benchmarkNms).toFloat(),
                    value(R.id.benchmarkWarmup).toInt(), value(R.id.benchmarkRepeats).toInt(), value(R.id.benchmarkThreads).toInt())
                vm.start(models[spinner.selectedItemPosition], config)
            } catch (_: IllegalArgumentException) {
                Toast.makeText(this, "请检查参数：阈值 >0 且 ≤1；预热 0–1000；轮数 1–100；线程 1–16。", Toast.LENGTH_LONG).show()
            }
        }
        findViewById<Button>(R.id.benchmarkCancel).setOnClickListener { vm.cancel() }
        findViewById<Button>(R.id.benchmarkExport).setOnClickListener { exportZip.launch(vm.exportName()) }
        vm.state.observe(this) { state ->
            findViewById<TextView>(R.id.benchmarkStatus).text = state.message
            findViewById<TextView>(R.id.benchmarkSelected).text = "已选择 ${state.selectedCount} 张图片"
            listOf(R.id.benchmarkModel, R.id.benchmarkSelect, R.id.benchmarkImportZip, R.id.benchmarkConfidence, R.id.benchmarkNms,
                R.id.benchmarkWarmup, R.id.benchmarkRepeats, R.id.benchmarkThreads).forEach { findViewById<View>(it).isEnabled = !state.busy }
            findViewById<Button>(R.id.benchmarkStart).isEnabled = !state.busy && state.selectedCount > 0 && models.isNotEmpty()
            findViewById<Button>(R.id.benchmarkCancel).isEnabled = state.canCancel
            findViewById<Button>(R.id.benchmarkExport).isEnabled = !state.busy && state.exportAvailable
            findViewById<ProgressBar>(R.id.benchmarkProgress).visibility = if (state.busy) View.VISIBLE else View.GONE
            if (state.busy) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (vm.state.value?.busy == true) Toast.makeText(this@BenchmarkActivity, "请先停止当前操作，等待文件整理完成。", Toast.LENGTH_SHORT).show()
                else finish()
            }
        })
    }
}
