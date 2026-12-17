"""One row per scheduled product. Use only after the result deadline."""
import csv
import argparse
import json
from evaluate import evaluate


def read_rows(path, columns):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: expected {columns}")
        rows = {}
        for n, row in enumerate(reader, 2):
            key = row["product_id"]
            value = row[columns[1]]
            if (None in row or not key or key.strip() != key
                    or key in rows or not value):
                raise ValueError(f"{path} row {n}: invalid or repeated ID/row {key!r}")
            rows[key] = value
        return rows


def reconcile(expected, received):
    truth = read_rows(expected, ["product_id", "truth"])
    outputs = read_rows(received, ["product_id", "status"])
    if not truth:
        raise ValueError("empty inspection plan")
    extra = outputs.keys() - truth.keys()
    if extra:
        raise ValueError(f"unexpected product IDs: {sorted(extra)}")
    rows = [{"product_id": k, "truth": v, "status": outputs.get(k, "ERROR")}
            for k, v in truth.items()]
    result = evaluate(rows)
    result["missing_ids"] = [k for k in truth if k not in outputs]
    result["reported_errors"] = [k for k in truth if outputs.get(k) == "ERROR"]
    result["rows"] = rows
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", default="lab/plan.csv")
    p.add_argument("--results", default="lab/received.csv")
    a = p.parse_args()
    print(json.dumps(reconcile(a.plan, a.results), indent=2, ensure_ascii=False))
