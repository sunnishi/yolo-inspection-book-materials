"""Teaching persistence layer; not power-loss durability certification."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import uuid
import numpy as np
from PIL import Image, ImageDraw


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_image(path):
    with Image.open(path) as src:
        src.load()
        return src.convert("RGB")


def image_quality(im):
    a = np.asarray(im.convert("L"), dtype=np.float64)
    return {"readable": True, "width": im.width, "height": im.height,
            "mean": float(a.mean()), "std": float(a.std()),
            "saturated_fraction": float(np.mean(a >= 250))}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_record(root, im, record):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_") + uuid.uuid4().hex
    temporary, final = root / (".pending_" + run_id), root / run_id
    temporary.mkdir(exist_ok=False)
    # Incomplete folders intentionally remain hidden for diagnosis on failure.
    data = dict(record, record_id=run_id, persisted_utc=utc_now())
    if im is not None:
        im.save(temporary / "input.png")
        view = im.copy()
        draw = ImageDraw.Draw(view)
        for d in data.get("detections", []):
            draw.rectangle(d["xyxy"], outline=(0, 180, 190), width=3)
            draw.text((d["xyxy"][0], max(18, d["xyxy"][1]) - 15),
                      f'{d["class_id"]}: {d["score"]:.3f}', fill=(0, 40, 60))
        draw.rectangle((0, 0, im.width, 25), fill=(15, 30, 48))
        draw.text((8, 7), data["status"] + " / " + data["reason"], fill="white")
        view.save(temporary / "annotated.png")
        data["input_png_sha256"] = sha256(temporary / "input.png")
        data["annotated_png_sha256"] = sha256(temporary / "annotated.png")
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with (temporary / "record.json").open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload + "\n")
        f.flush()
        os.fsync(f.fileno())
    temporary.rename(final)
    return final
