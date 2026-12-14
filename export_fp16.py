"""Export the fixed-size, FP32-I/O FP16 ONNX model used by the Android benchmark."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
NAMES = {"A0": "yolo11", "A2": "mobileone_yolo11", "A10": "mobileone_aifi_yolo11"}


def sort_graph(model):
    ready = {v.name for v in model.graph.input} | {w.name for w in model.graph.initializer} | {""}
    pending, ordered = list(model.graph.node), []
    while pending:
        runnable = [n for n in pending if set(n.input) <= ready]
        if not runnable:
            raise ValueError("Cannot sort the FP16 graph")
        for n in runnable:
            ordered.append(n)
            ready.update(n.output)
            pending.remove(n)
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    return model


def export(weights, key):
    dest = ROOT / "android/app/src/main/assets/models" / (NAMES[key] + "_fp16.onnx")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        pt = Path(tmp) / "source.pt"
        shutil.copyfile(weights, pt)
        model = YOLO(str(pt))
        if [model.names[i] for i in range(len(model.names))] != ["block", "crack", "foreign", "hole"]:
            raise ValueError("Checkpoint has different class labels")
        fp32 = model.export(format="onnx", imgsz=640, batch=1, dynamic=False, half=False,
                            simplify=False, opset=17, nms=False, device="cpu")
        graph = sort_graph(convert_float_to_float16(onnx.load(fp32), keep_io_types=True))
        onnx.checker.check_model(graph)
        session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
        pred = session.run(None, {"images": np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
        assert pred.shape == (1, 8, 8400) and np.isfinite(pred).all()
        onnx.save(graph, dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=NAMES)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    export(args.weights, args.key)
