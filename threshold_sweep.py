"""Calculated score fixtures for threshold selection, not model measurements."""
from pathlib import Path
import csv
import json
from evaluate import evaluate


def main():
    out = Path("results/threshold_example"); out.mkdir(parents=True, exist_ok=True)
    # Explicit hand-designed scores. Do not label these as a YOLO benchmark.
    values = {"NG": [.05]*1 + [.30]*3 + [.42]*3 + [.52]*3 + [.67]*4 + [.85]*86,
              "OK": [.05]*837 + [.20]*36 + [.52]*18 + [.67]*6 + [.85]*3}
    scores = [{"product_id": f"{truth}_{i:04d}", "truth": truth, "score": s}
              for truth, vs in values.items() for i, s in enumerate(vs)]
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scores[0].keys());w.writeheader();w.writerows(scores)
    summaries = []
    for name, low, high in [("A", .15, .45), ("B", .25, .60), ("C", .40, .75)]:
        rows = [{"product_id": r["product_id"], "truth": r["truth"],
                 "status": "NG" if r["score"] >= high else "REVIEW" if r["score"] >= low else "OK"}
                for r in scores]
        report = evaluate(rows)
        review = sum(report["matrix"][t]["REVIEW"] for t in ["OK", "NG"])
        report.update(name=name, review_threshold=low, ng_threshold=high,
                      review_count=review, review_minutes_at_20_seconds=review/3,
                      source="hand-designed score calculation, NOT YOLO measurements")
        with (out / f"products_{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        (out / f"report_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summaries.append(report)
    (out / "comparison.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
