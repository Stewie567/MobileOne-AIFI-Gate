import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from evaluate_phone_benchmark import evaluate


class PhoneEvaluationTest(unittest.TestCase):
    def fixture(self, root, detections, complete=True):
        labels = root / "labels"
        labels.mkdir()
        (labels / "object.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        (labels / "empty.txt").write_text("")
        records = [{"image_id": 1, "file_name": "object.png", "status": "ok", "width": 100, "height": 100, "detections": detections},
                   {"image_id": 2, "file_name": "empty.png", "status": "ok", "width": 100, "height": 100, "detections": []}]
        archive = root / "result.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("summary.json", json.dumps({"schema_version": 1, "complete": complete, "status": "completed", "selected_images": 2,
                                                  "labels": ["defect"], "model_asset": "test.onnx"}))
            z.writestr("predictions.jsonl", "\n".join(json.dumps(r) for r in records))
        return archive, labels

    def test_perfect_predictions_and_negative_image(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.fixture(Path(temp), [{"class_id": 0, "confidence": .9, "bbox_xyxy": [25, 25, 75, 75]}])
            result = evaluate(*args)
            self.assertEqual(result["evaluated_images"], 2)
            self.assertGreater(result["map50_95"], .99)

    def test_all_missed_objects_have_zero_map(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(evaluate(*self.fixture(Path(temp), []))["map50"], 0)

    def test_partial_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                evaluate(*self.fixture(Path(temp), [], complete=False))

    def test_missing_empty_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            archive, labels = self.fixture(Path(temp), [])
            (labels / "empty.txt").unlink()
            with self.assertRaises(ValueError):
                evaluate(archive, labels)


if __name__ == "__main__":
    unittest.main()
