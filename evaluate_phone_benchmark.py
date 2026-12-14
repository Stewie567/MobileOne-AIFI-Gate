"""Compute mAP from a phone benchmark ZIP and YOLO-format ground-truth labels."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class


def evaluate(archive: Path, labels_dir: Path, allow_subset=False):
    with zipfile.ZipFile(archive) as zip_file:
        summary = json.loads(zip_file.read("summary.json"))
        if summary.get("schema_version") != 1 or not summary.get("complete") or summary.get("status") != "completed":
            raise ValueError("Only complete, successful schema-v1 benchmark exports can be evaluated.")
        records = [json.loads(line) for line in zip_file.read("predictions.jsonl").decode("utf-8").splitlines() if line.strip()]
    if len(records) != summary["selected_images"] or not records:
        raise ValueError("Prediction image count does not match selected_images.")
    names = summary["labels"]
    stems = []
    ids = set()
    for record in records:
        filename = record["file_name"]
        if Path(filename).name != filename or "/" in filename or "\\" in filename:
            raise ValueError(f"Expected a base filename: {filename}")
        if record["status"] != "ok" or record["image_id"] in ids:
            raise ValueError("Failed images or duplicate image IDs in predictions.")
        ids.add(record["image_id"])
        stems.append(Path(filename).stem)
    if len(set(stems)) != len(stems):
        raise ValueError("Multiple images have the same filename stem; cannot uniquely match YOLO labels.")
    available = {p.stem for p in labels_dir.glob("*.txt")}
    missing = set(stems) - available
    if missing:
        raise ValueError(f"Missing ground truth (empty images also need empty .txt files): {sorted(missing)[:10]}")
    if not allow_subset and available != set(stems):
        raise ValueError("Export does not cover this entire label directory. Use the matching test labels or explicitly pass --allow-subset.")
    matcher = SimpleNamespace(iouv=torch.linspace(.5, .95, 10))
    stats = []
    for record, stem in zip(records, stems):
        width, height = record["width"], record["height"]
        if width <= 0 or height <= 0:
            raise ValueError("Invalid original image dimensions")
        text = (labels_dir / f"{stem}.txt").read_text(encoding="utf-8-sig").strip()
        rows = [line.split() for line in text.splitlines()] if text else []
        if any(len(row) != 5 for row in rows):
            raise ValueError(f"Expected YOLO detection labels: class cx cy width height, in {stem}.txt")
        target = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
        if not np.isfinite(target).all() or ((target[:, 1:] < 0) | (target[:, 1:] > 1)).any():
            raise ValueError(f"Non-finite or non-normalized ground truth: {stem}.txt")
        if ((target[:, 0] < 0) | (target[:, 0] >= len(names)) | (target[:, 0] != np.floor(target[:, 0]))).any():
            raise ValueError(f"Ground-truth class IDs do not match model labels: {stem}.txt")
        gt_cls = torch.from_numpy(target[:, 0])
        xywh = torch.from_numpy(target[:, 1:]) * torch.tensor([width, height, width, height])
        gt_boxes = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), 1)
        detections = record["detections"]
        boxes = torch.tensor([d["bbox_xyxy"] for d in detections], dtype=torch.float32).reshape(-1, 4)
        scores = torch.tensor([d["confidence"] for d in detections], dtype=torch.float32)
        classes = torch.tensor([d["class_id"] for d in detections], dtype=torch.float32)
        if not (torch.isfinite(boxes).all() and torch.isfinite(scores).all() and torch.isfinite(classes).all()):
            raise ValueError("Non-finite prediction")
        if ((classes < 0) | (classes >= len(names)) | (classes != classes.floor())).any() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Invalid prediction class or confidence")
        correct = BaseValidator.match_predictions(matcher, classes, gt_cls, box_iou(gt_boxes, boxes))
        stats.append((correct.numpy(), scores.numpy(), classes.numpy(), gt_cls.numpy()))
    arrays = [np.concatenate([row[i] for row in stats]) for i in range(4)]
    if not arrays[3].size:
        raise ValueError("No ground-truth objects: mAP is undefined for an all-negative dataset.")
    present = np.unique(arrays[3]).astype(int)
    if arrays[1].size:
        metrics = ap_per_class(*arrays)
        ap, present = metrics[5], metrics[6]
    else:
        ap = np.zeros((len(present), 10))
    return {"model_asset": summary["model_asset"], "model_sha256": summary.get("model_sha256"),
            "evaluated_images": len(records), "ground_truth_objects": len(arrays[3]),
            "map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
            "per_class": [{"class_id": int(cls), "label": names[cls], "ap50": float(ap[i, 0]), "ap50_95": float(ap[i].mean())}
                          for i, cls in enumerate(present)],
            "classes_without_ground_truth": [name for i, name in enumerate(names) if i not in present],
            "phone_pipeline": summary.get("pipeline"), "phone_inference": summary.get("inference"),
            "note": "Uses phone post-NMS predictions as exported; no additional NMS. mAP averages classes with ground truth."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--labels", type=Path, required=True, help="Directory of YOLO ground-truth .txt files")
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.archive, args.labels, args.allow_subset)
    output = args.output or args.archive.with_suffix(".metrics.json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Images: {result['evaluated_images']}; mAP50: {result['map50']:.4f}; mAP50-95: {result['map50_95']:.4f}")
    print(f"Saved: {output}")
