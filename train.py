"""Run a traceable Ultralytics training experiment."""
from pathlib import Path
import argparse
import json
import platform
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--name", default="baseline")
    a = p.parse_args()
    if min(a.epochs, a.imgsz, a.batch) <= 0:
        p.error("epochs, imgsz, batch must be positive")
    if not Path(a.data).is_file():
        p.error("dataset yaml does not exist")
    target = Path("runs") / a.name
    if target.exists():
        p.error("experiment exists; use a new name")
    import ultralytics
    import torch
    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=str(Path(a.data).resolve()), epochs=a.epochs, imgsz=a.imgsz,
                batch=a.batch, device=a.device, project=str(Path("runs").resolve()), name=a.name,
                seed=42, deterministic=True, workers=0, plots=True,
                mosaic=0.0, mixup=0.0, flipud=0.0, fliplr=0.0,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.1,
                degrees=3.0, translate=0.02, scale=0.1)
    save_dir = Path(model.trainer.save_dir)
    record = {"arguments": vars(a), "python": sys.version, "platform": platform.platform(),
              "torch": torch.__version__, "ultralytics": ultralytics.__version__}
    (save_dir / "book_environment.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("OUTPUT:", save_dir.resolve())


if __name__ == "__main__":
    main()
