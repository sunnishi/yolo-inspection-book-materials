"""Product-level four-state evaluation; not object-detection mAP."""
import argparse
import csv
import json
import math
from pathlib import Path


def evaluate(rows):
    matrix = {truth: {s: 0 for s in ("OK", "NG", "REVIEW", "ERROR")} for truth in ("OK", "NG")}
    ids = set()
    for r in rows:
        key = r.get("product_id")
        if not isinstance(key, str) or not key or key.strip() != key:
            raise ValueError(f"invalid product_id or surrounding whitespace: {key!r}")
        if key in ids:
            raise ValueError("missing or duplicate product_id")
        ids.add(r["product_id"])
        if r["truth"] not in matrix or r["status"] not in matrix["OK"]:
            raise ValueError("unknown truth or output status")
        matrix[r["truth"]][r["status"]] += 1
    good, bad = sum(matrix["OK"].values()), sum(matrix["NG"].values())
    ratio = lambda n, d: n / d if d else None
    missed = matrix["NG"]["OK"]
    return {"matrix": matrix, "n_ok": good, "n_ng": bad,
            "ng_to_ok_rate": ratio(missed, bad),
            "ok_to_ng_rate": ratio(matrix["OK"]["NG"], good),
            "ng_auto_ng_rate": ratio(matrix["NG"]["NG"], bad),
            "ok_auto_ok_rate": ratio(matrix["OK"]["OK"], good),
            "review_rate_all": ratio(sum(matrix[t]["REVIEW"] for t in matrix), good+bad),
            "error_rate_all": ratio(sum(matrix[t]["ERROR"] for t in matrix), good+bad),
            "zero_miss_one_sided_95_upper": -math.expm1(math.log(.05)/bad) if bad and missed == 0 else None,
            "upper_bound_assumption": "independent NG products with identical miss probability; zero misses only"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--csv", required=True); p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if len(set(cols)) != len(cols) or not {"product_id", "truth", "status"} <= set(cols):
            raise ValueError("invalid or duplicate headers")
        rows = list(reader)
        if any(None in r or None in r.values() for r in rows):
            raise ValueError("inconsistent column count")
        result = evaluate(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
