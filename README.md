# MobileOne-AIFI-Gate

Code and updated YOLO annotations for **Lightweight Conveyor Belt Defect Detection with Ordered Attention and Gated Residual Fusion**.

The detector uses a reparameterized MobileOne backbone. At stride 32, C2PSA precedes AIFI. A channel gate uses the sum of average- and maximum-pooled features to weight the complete encoder response before adding the input. The final model uses four heads, a 256-dimensional feed-forward layer and 1,994,028 fused parameters.

- [Model configurations](configs) · [MobileOne and gated attention](extensions) · [Training and evaluation](experiment.py)
- [Images, labels and split audit](dataset) · [Checksums](dataset/SHA256SUMS)
- [Android benchmark](android) · [FP16 export](export_fp16.py) · [Phone evaluation](evaluate_phone_benchmark.py)

## Data

The repository contains 2,345 JPEG images and 13,987 updated boxes for block, crack, foreign and hole. Cloning downloads all images directly. The original split has 1,876 training, 234 validation and 235 test files.

**Split caveat.** Two validation and two test images have byte-identical copies in the training set. [The dataset notes](dataset/README.md) explain the overlap, including repeated training files and limitations of file-based filtering. Run `python verify_data.py` before the optional `--filtered` evaluation. That option keeps 232 validation and 233 test images. It cannot rule out other related frames.

## Setup

Use a fresh Python environment (Python 3.10 or 3.11 recommended). Install PyTorch and torchvision for your hardware first. The local model checks used PyTorch 2.10.0 and torchvision 0.25.0. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python prepare.py
python verify_data.py
python check_models.py
python -m unittest test_evaluate_phone_benchmark
```

Run `prepare.py` once. It verifies the SHA-256 of the official Ultralytics 8.4.50 wheel, creates a local source tree and registers the supplied modules without editing site-packages. For offline preparation use `python prepare.py --wheel /path/to/ultralytics-8.4.50-py3-none-any.whl`. Use the repository entry points so the local parser is on the import path. The model checks compare predictions before and after fusion and verify the fused parameter counts and output shapes of all 13 configurations.

## Experiments

```bash
python experiment.py train --model A0 --seed 0
python experiment.py train --model A9 --seed 0
python experiment.py train --model A10 --seed 0
python experiment.py eval --weights runs/A10_seed0/weights/best.pt
python experiment.py eval --weights runs/A10_seed0/weights/best.pt --filtered
```

Repeat with seeds 1 and 2. Use the actual run directory printed by the trainer if a name has already been used. Training defaults to 400 epochs per stage, batch size 16, input size 640, automatic optimizer selection and no early stopping. For a short execution check use `--epochs 1`. Use `--device cpu --workers 0` for CPU-only runs. Only use checkpoints from trusted sources.

| ID | Architecture | Training |
|---|---|---|
| A0 | YOLO11n | Single |
| A1 | YOLO11n with AIFI before C2PSA, 8 heads | Single |
| A2 | MobileOne with SPPF and C2PSA | Single / stage 1 |
| A3, A6 | MobileOne, AIFI then C2PSA, 8 heads | Two-stage, single |
| A4 | MobileOne, C2PSA then AIFI, 8 heads | Two-stage |
| A5, A8 | MobileOne, C2PSA then AIFI, 4 heads | Single, two-stage |
| A7 | MobileOne, gated AIFI then C2PSA, 4 heads | Two-stage |
| A9, A10 | MobileOne, C2PSA then gated AIFI, 4 heads | Single, two-stage |
| ShuffleNet, GhostNet | Alternative lightweight backbones | Single |

The two-stage command trains A2 first, transfers compatible weights and freezes the first five layers for stage 2. Pass `--stage1 runs/A2_seed0/weights/best.pt` to reuse a matching first-stage checkpoint. The single-stage command builds from YAML by default. Supply `--init` for an explicit local initialization checkpoint. Record initialization, data version and effective epochs with any new results.

These are portable configurations reconstructed from the research code and reported architecture. The parser takes the actual AIFI feed-forward dimension directly. Historical YAML files using width scaling may encode it differently. This release provides code and data, without trained weights, full historical training logs or a claim of bit-for-bit score reproduction.

## Phone benchmark

1. Generate assets with `python export_fp16.py A10 runs/A10_seed0/weights/best.pt`. Repeat with A0 and A2 and their corresponding weights to compare all three. Each command places the model under `android/app/src/main/assets/models/`. Export uses static 640 × 640 inputs, opset 17 and FP32 input/output tensors. FP16 model storage does not imply that all CPU operations run in half precision.
2. Open `android/` in Android Studio with SDK 36.1 and a compatible JDK. Build after exporting assets. The Android project uses ONNX Runtime 1.20.0. The A10 menu entry is **MobileOne-AIFI-YOLO11 · FP16**.
3. Transfer only the test images to the phone. Select the batch benchmark and import the JPEGs or a ZIP of them. Use confidence 0.001, class-aware NMS IoU 0.45, four CPU threads, 50 warm-up runs and three measured passes. Export the resulting ZIP.
4. Run `python evaluate_phone_benchmark.py results.zip --labels dataset/labels/test`. The evaluator uses the phone's post-NMS predictions. For a ZIP containing exactly the filtered subset, add `--allow-subset` and check the evaluated image count.

Desktop evaluation uses IoU 0.70 for NMS. Compare detectors within each protocol. Do not attribute differences between the two protocols solely to numerical precision.

## Software and data terms

This project adapts [Ultralytics](https://github.com/ultralytics/ultralytics) 8.4.50 and [Apple MobileOne](https://github.com/apple/ml-mobileone). See the [upstream license texts and acknowledgments](notices) and source headers. The Ultralytics-derived implementation is subject to AGPL-3.0. Software notices do not grant a license to the dataset. See [data provenance and reuse](dataset/README.md).
