package com.example.yolo11

enum class OutputFormat { END_TO_END, RAW_CLASS_SCORES }

data class ModelSpec(
    val assetName: String,
    val displayName: String,
    val labels: List<String>,
    val outputFormat: OutputFormat,
    val precisionProfile: String = "fp32",
    val precisionNote: String = "FP32 模型"
) {
    override fun toString() = displayName
}

object ModelCatalog {
    private val beltLabels = listOf("block", "crack", "foreign", "hole")
    private val beltModels = listOf(
        "yolo11" to "YOLO11",
        "mobileone_yolo11" to "MobileOne-YOLO11",
        "mobileone_aifi_yolo11" to "MobileOne-AIFI-YOLO11"
    ).flatMap { (file, name) ->
        (if (file == "yolo11") listOf("fp16", "int8") else listOf("fp16", "int8", "int8_full", "int8_qdq_minmax")).map { precision ->
            val asset = "${file}_${precision}.onnx"
            val full = precision == "int8_full"
            val qdqMinMax = precision == "int8_qdq_minmax" || (file == "yolo11" && precision == "int8")
            val label = when { precision == "fp16" -> "FP16"; qdqMinMax -> "INT8 QDQ-MinMax"; full -> "INT8 全量"; else -> "INT8 混合" }
            val profile = when { precision == "fp16" -> "fp16"; qdqMinMax -> "int8_qdq_minmax"; full -> "int8_all_conv_matmul_gemm_qoperator"; else -> "int8_hybrid" }
            val note = when {
                precision == "fp16" -> "FP16 权重；输入输出为 FP32，实际运算精度由执行器决定。"
                qdqMinMax -> "与 YOLO11 基线一致：QDQ + MinMax、同批校准图片、逐通道 INT8，量化全部 Conv/MatMul/Gemm；执行器仍可能保留浮点运算。"
                full -> "所有 Conv / MatMul / Gemm 均做 INT8 量化；其他算子及输入输出仍可能为 FP32，并非所有算子都是 INT8。"
                else -> "INT8 混合：首层、检测头和注意力矩阵计算保留 FP32。"
            }
            asset to ModelSpec(asset, "$name · $label", beltLabels, OutputFormat.RAW_CLASS_SCORES, profile, note)
        }
    }.toMap()
    private val knownModels = beltModels + mapOf(
        "yolo26n.onnx" to ModelSpec(
            "yolo26n.onnx", "YOLO26n (COCO) · FP32",
            listOf("person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"),
            OutputFormat.END_TO_END
        ),
        "mobileone_aifi_gate_res.onnx" to ModelSpec(
            "mobileone_aifi_gate_res.onnx", "MobileOne Defects (original) · FP32",
            listOf("block", "crack", "foreign", "hole"), OutputFormat.RAW_CLASS_SCORES
        )
    )

    fun discover(assetNames: Array<String>): List<ModelSpec> = knownModels.values
        .filter { it.assetName in assetNames }
}
