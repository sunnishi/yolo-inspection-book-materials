"""Freeze the model/config first; test split is for final evaluation."""
from pathlib import Path
import argparse
import json
from evidence import sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--device", default="cpu"); p.add_argument("--name", required=True)
    a = p.parse_args()
    if not Path(a.model).is_file() or not Path(a.data).is_file():
        p.error("local model and dataset yaml required")
    if (Path("runs") / a.name).exists():
        p.error("output exists; choose a new evaluation name")
    from ultralytics import YOLO
    metrics = YOLO(a.model).val(data=str(Path(a.data).resolve()), split=a.split,
              imgsz=640, device=a.device, workers=0, plots=True,
              project=str(Path("runs").resolve()), name=a.name)
    summary = {"split": a.split, "model_sha256": sha256(a.model),
        "dataset_yaml_sha256": sha256(a.data), "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map), "class_map50_95": [float(v) for v in metrics.box.maps]}
    out = Path(metrics.save_dir) / "book_metrics.json"
    out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    main()
