"""Verify the paper architectures, their fused sizes and a 640-pixel forward pass."""
import os
from pathlib import Path
os.environ.setdefault("YOLO_OFFLINE", "true")
import torch
import ultralytics
from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parent
EXPECTED = dict(zip([f"A{i}" for i in range(11)] + ["ShuffleNet", "GhostNet"],
                    [2582932, 2814484, 1696940, 1928492, 1928492, 1928492, 1928492,
                     1994028, 1928492, 1994028, 1994028, 3206044, 1788462]))


def check():
    assert Path(ultralytics.__file__).resolve().parent == ROOT / "ultralytics", "Run prepare.py first"
    torch.set_num_threads(3)
    torch.manual_seed(0)
    x = torch.rand(1, 3, 640, 640)
    failures = []
    for key, expected in EXPECTED.items():
        model = DetectionModel(str(ROOT / "configs" / (key + ".yaml")), verbose=False).eval()
        for layer in model.model:
            if type(layer).__name__ in ("AIFI", "AIFI_Gate"):
                assert layer.ma.num_heads == (8 if key in ("A1", "A3", "A4", "A6") else 4)
                assert layer.fc1.out_features == 256
        with torch.no_grad():
            before = model(x)[0]
            model.fuse(verbose=False)
            count = sum(p.numel() for p in model.parameters())
            after = model(x)[0]
            print(key, count, tuple(after.shape), flush=True)
            if count != expected:
                failures.append((key, count, expected))
            assert tuple(after.shape) == (1, 8, 8400)
            torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-3)
    assert not failures, failures


if __name__ == "__main__":
    check()
