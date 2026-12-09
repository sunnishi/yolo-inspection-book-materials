import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from policy import DEFAULT, decide, validate_config
from demo import make_image
from evidence import image_quality, save_record, read_image, sha256
from evaluate import evaluate
from prepare_dataset import check_label, inside, prepare


class PolicyContracts(unittest.TestCase):
    def setUp(self):
        self.im, labels = make_image(1)
        self.q = image_quality(self.im)
        self.ds = [{"class_id": cl, "score": .92, "xyxy": list(b)} for cl, b in labels]

    def defect(self, score):
        return self.ds + [{"class_id": 2, "score": score, "xyxy": [410, 280, 450, 325]}]

    def test_ok(self):
        self.assertEqual(decide(self.ds, self.q)["status"], "OK")

    def test_defect_at_ng_threshold(self):
        self.assertEqual(decide(self.defect(.6), self.q)["status"], "NG")

    def test_defect_at_review_threshold(self):
        self.assertEqual(decide(self.defect(.25), self.q)["status"], "REVIEW")

    def test_below_review(self):
        self.assertEqual(decide(self.defect(.249), self.q)["status"], "OK")

    def test_quality_precedes_defect(self):
        self.assertEqual(decide(self.defect(.99), dict(self.q, mean=1))["reason"], "DARK_IMAGE")

    def test_unreadable(self):
        self.assertEqual(decide([], {"readable": False})["status"], "ERROR")

    def test_size_mismatch(self):
        self.assertEqual(decide(self.ds, dict(self.q, width=10))["status"], "ERROR")

    def test_no_part_not_ok(self):
        self.assertEqual(decide([], self.q)["reason"], "PART_COUNT")

    def test_multiple_parts_not_ok(self):
        self.assertEqual(decide(self.ds + [self.ds[0]], self.q)["reason"], "PART_COUNT")

    def test_missing_connector_not_ok(self):
        self.assertEqual(decide(self.ds[:1], self.q)["reason"], "CONNECTOR_UNCERTAIN")

    def test_weak_extra_connector_not_silently_dropped(self):
        d = dict(self.ds[1], score=.2)
        self.assertEqual(decide(self.ds + [d], self.q)["reason"], "CONNECTOR_UNCERTAIN")

    def test_candidate_outside(self):
        d = {"class_id": 2, "score": .9, "xyxy": [0, 0, 20, 20]}
        self.assertEqual(decide(self.ds + [d], self.q)["reason"], "CANDIDATE_OUTSIDE_PART")

    def test_nan_detection(self):
        self.assertEqual(decide(self.defect(float("nan")), self.q)["status"], "ERROR")

    def test_unknown_class(self):
        d = {"class_id": 3, "score": .8, "xyxy": [1, 1, 2, 2]}
        self.assertEqual(decide(self.ds + [d], self.q)["status"], "ERROR")

    def test_invalid_box(self):
        d = {"class_id": 2, "score": .8, "xyxy": [20, 30, 10, 40]}
        self.assertEqual(decide(self.ds + [d], self.q)["status"], "ERROR")

    def test_config_order(self):
        with self.assertRaises(ValueError):
            validate_config(dict(DEFAULT, defect_review=.8))

    def test_config_missing_key(self):
        c = dict(DEFAULT); c.pop("candidate_conf")
        with self.assertRaises(ValueError):
            validate_config(c)

    def test_saved_evidence_reopens(self):
        with tempfile.TemporaryDirectory() as d:
            record = dict(decide(self.ds, self.q), detections=self.ds)
            a = save_record(d, self.im, record)
            b = save_record(d, self.im, record)
            self.assertNotEqual(a, b)
            result = json.loads((a / "record.json").read_text())
            self.assertEqual(result["status"], "OK")
            self.assertEqual(read_image(a / "annotated.png").size, (640, 480))
            self.assertEqual(sha256(a / "input.png"), result["input_png_sha256"])
            self.assertEqual(len(list(Path(d).glob(".pending*"))), 0)

    def test_save_failure_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "file"; p.write_text("occupied")
            with self.assertRaises(OSError):
                save_record(p, self.im, {"status": "OK", "reason": "test"})


class EvaluationContracts(unittest.TestCase):
    def test_no_denominator_is_null(self):
        r = evaluate([])
        self.assertIsNone(r["ng_to_ok_rate"])
        self.assertIsNone(r["zero_miss_one_sided_95_upper"])

    def test_duplicate_product_rejected(self):
        r = {"product_id": "a", "truth": "NG", "status": "OK"}
        with self.assertRaises(ValueError):
            evaluate([r, r])

    def test_review_is_not_detection_success(self):
        rows = [{"product_id": str(i), "truth": "NG", "status": "REVIEW"} for i in range(100)]
        r = evaluate(rows)
        self.assertEqual(r["ng_auto_ng_rate"], 0)
        self.assertAlmostEqual(r["zero_miss_one_sided_95_upper"], 1-.05**.01)

    def test_nonzero_misses_no_zero_formula(self):
        r = evaluate([{"product_id": "1", "truth": "NG", "status": "OK"}])
        self.assertIsNone(r["zero_miss_one_sided_95_upper"])


class DatasetContracts(unittest.TestCase):
    def test_outside_box_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.txt"; p.write_text("0 .95 .5 .2 .1\n")
            with self.assertRaises(ValueError):
                check_label(p)

    def test_empty_confirmed_negative(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.txt"; p.write_text("")
            self.assertEqual(check_label(p), [])

    def test_missing_label_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                check_label(Path(d) / "missing.txt")

    def test_duplicate_label_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.txt"; p.write_text("0 .5 .5 .2 .1\n0 .5 .5 .2 .1\n")
            with self.assertRaises(ValueError):
                check_label(p)

    def test_path_escape(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                inside(Path(d), "../outside.png")

    def test_identical_content_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            im, labels = make_image(1, True)
            rows = []
            for i in range(5):
                im.save(root / f"{i}.png")
                (root / f"{i}.txt").write_text("0 .5 .5 .5 .5\n1 .5 .5 .1 .1\n2 .5 .5 .02 .02\n")
                rows.append({"image": f"{i}.png", "label": f"{i}.txt", "group": str(i)})
            with (root / "m.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
            with self.assertRaisesRegex(ValueError, "crosses split"):
                prepare(root, root / "m.csv", root / "out")


if __name__ == "__main__":
    unittest.main()
