"""Single-image example. Never writes to a PLC or physical equipment."""
from pathlib import Path
import argparse
import json
import sys
import time
from evidence import image_quality, read_image, save_record, sha256, utc_now
from policy import CLASSES, DEFAULT, decide, validate_config


def run(image, model_path, config_path, out, device="cpu"):
    started = time.perf_counter()
    record = {"source": Path(image).name, "started_utc": utc_now(), "detections": [],
              "quality": {"readable": False}, "source_type": "YOLO_prediction"}
    im = None
    try:
        c = validate_config(json.loads(Path(config_path).read_text(encoding="utf-8")))
        record["config"] = c
        record["config_sha256"] = sha256(config_path)
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"model file not found: {model_path}")
        record["model_sha256"] = sha256(model_path)
        im = read_image(image)
        record["source_sha256"] = sha256(image)
        q = image_quality(im); record["quality"] = q
        if [im.width, im.height] != [c["width"], c["height"]]:
            record.update(status="ERROR", reason="IMAGE_SIZE")
        else:
            import ultralytics
            from ultralytics import YOLO
            record["ultralytics"] = ultralytics.__version__
            m = YOLO(str(model_path))
            names = {int(k): v for k, v in m.names.items()}
            if names != CLASSES:
                raise ValueError("model class map does not match policy")
            t = time.perf_counter()
            result = m.predict(im, conf=c["candidate_conf"], imgsz=640,
                               device=device, rect=False, verbose=False)[0]
            boxes = result.boxes
            ds = [{"class_id": int(cl), "score": float(sc), "xyxy": [float(v) for v in box]}
                  for box, cl, sc in zip(boxes.xyxy.cpu().tolist(),
                      boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist())]
            record["prediction_wall_ms"] = (time.perf_counter() - t) * 1000
            record["detections"] = ds
            record.update(decide(ds, q, c))
    except Exception as e:
        record.update(status="ERROR", reason="PIPELINE_EXCEPTION", error_type=type(e).__name__, error=str(e))
        # Malformed candidates must not break JSON serialization or drawing.
        record["detections"] = []
    record["before_save_wall_ms"] = (time.perf_counter() - started) * 1000
    if record["status"] == "ERROR":
        record["detections"] = []
    destination = save_record(out, im, record)
    return record, destination


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True); p.add_argument("--model", required=True)
    p.add_argument("--config", default="config.json"); p.add_argument("--out", default="results")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    try:
        result, destination = run(a.image, a.model, a.config, a.out, a.device)
        shown = {"status": result["status"], "reason": result["reason"], "path": str(destination)}
        if "error" in result:
            shown["error"] = result["error"]
        print(json.dumps(shown, ensure_ascii=False))
        sys.exit(2 if result["status"] == "ERROR" else 0)
    except Exception as e:
        print("PERSISTENCE_FAILURE: " + str(e), file=sys.stderr)
        sys.exit(3)
