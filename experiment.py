"""Portable training/evaluation entry point for the conveyor belt experiments."""
import argparse
from pathlib import Path
import os
from check_models import EXPECTED, ROOT

TWO_STAGE = {"A3", "A4", "A7", "A8", "A10"}


def run(args):
    import ultralytics
    from ultralytics import YOLO
    if Path(ultralytics.__file__).resolve().parent != ROOT / "ultralytics":
        raise RuntimeError("Run prepare.py in this repository first.")
    data = ROOT / "dataset" / ("filtered.yaml" if args.filtered else "belt.yaml")
    if args.filtered and not (data.parent / "filtered_test.txt").exists():
        raise RuntimeError("Run verify_data.py before using --filtered.")
    common = dict(data=str(data), imgsz=640, batch=args.batch, workers=args.workers,
                  device=args.device, project=str(ROOT / "runs"))
    if args.action == "eval":
        return YOLO(str(args.weights)).val(**common, split="test", half=False, conf=0.001,
                                           iou=0.7, max_det=300, name=args.weights.parent.parent.name + "_test")

    def train(key, initial=None):
        model = YOLO(str(ROOT / "configs" / f"{key}.yaml"))
        if initial:
            model.load(str(initial))
        options = dict(common, name=f"{key}_seed{args.seed}", seed=args.seed,
                       epochs=args.epochs, deterministic=True, patience=0, optimizer="auto")
        if key in TWO_STAGE:
            options["freeze"] = 5
        model.train(**options)
        best = Path(model.trainer.best)
        if not best.is_file():
            raise FileNotFoundError(best)
        return best

    if args.model in TWO_STAGE:
        stage1 = args.stage1 or train("A2")
        return train(args.model, stage1)
    return train(args.model, args.init)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "eval"])
    parser.add_argument("--model", choices=sorted(EXPECTED), default="A10")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=400, help="Per stage")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="For example 0 or cpu")
    parser.add_argument("--weights", type=Path, help="Local checkpoint for evaluation")
    parser.add_argument("--init", type=Path, help="Optional initial weights for a single-stage model")
    parser.add_argument("--stage1", type=Path, help="Existing A2 checkpoint from the same seed")
    parser.add_argument("--filtered", action="store_true", help="Exclude exact training copies from validation/test")
    args = parser.parse_args()
    if args.action == "eval" and not args.weights:
        parser.error("eval requires --weights")
    if args.init and args.model in TWO_STAGE or args.stage1 and args.model not in TWO_STAGE:
        parser.error("Use --stage1 for two-stage models and --init for single-stage models.")
    for file in [args.weights, args.init, args.stage1]:
        if file and not file.is_file():
            parser.error(f"Missing local file: {file}")
    print(run(args))
