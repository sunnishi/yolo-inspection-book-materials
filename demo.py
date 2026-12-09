"""Generate original synthetic teaching images and fixed-candidate policy cases."""
from pathlib import Path
import csv
import json
import random
import numpy as np
from PIL import Image, ImageDraw
from policy import DEFAULT, decide
from evidence import image_quality, save_record, utc_now


def make_image(seed=0, defect=False, connector=True):
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(78, 3, (480, 640, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((100, 80, 540, 400), radius=18, fill=(183, 186, 190), outline=(225, 226, 228), width=3)
    for cx, cy in [(130, 110), (510, 110), (130, 370), (510, 370)]:
        d.ellipse((cx-12, cy-12, cx+12, cy+12), fill=(48, 52, 56), outline=(220, 222, 225), width=2)
    labels = [(0, (100, 80, 540, 400))]
    if connector:
        d.rectangle((250, 170, 390, 245), fill=(42, 51, 62), outline=(15, 23, 31), width=3)
        for px in range(262, 386, 18):
            d.rectangle((px, 180, px+7, 228), fill=(208, 179, 90))
        labels.append((1, (250, 170, 390, 245)))
    if defect:
        offset = int(rng.integers(-12, 13))
        d.line([(410, 290+offset), (435, 316+offset), (453, 306+offset)], fill=(38, 41, 43), width=5)
        labels.append((2, (406, 286+offset, 458, 322+offset)))
    return im, labels


def main():
    root = Path("demo")
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(exist_ok=True)
    rows = []
    for group in range(12):
        for i in range(5):
            name = f"L{group:02d}_{i:03d}"
            im, labels = make_image(100 * group + i, defect=(i in [1, 3]), connector=(i != 4))
            im.save(root / "images" / (name + ".png"))
            lines = []
            for cl, (x1, y1, x2, y2) in labels:
                lines.append(f"{cl} {(x1+x2)/1280:.8f} {(y1+y2)/960:.8f} {(x2-x1)/640:.8f} {(y2-y1)/480:.8f}")
            (root / "labels" / (name + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
            rows.append({"image": f"images/{name}.png", "label": f"labels/{name}.txt", "group": f"L{group:02d}"})
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "label", "group"]); w.writeheader(); w.writerows(rows)
    cases = [("ok", False, True, False), ("defect", True, True, False),
             ("missing", False, False, False), ("dark", True, True, True)]
    outputs = []
    for name, defect, connector, dark in cases:
        im, labels = make_image(999, defect, connector)
        if dark:
            im = Image.fromarray((np.asarray(im) * 0.08).astype(np.uint8))
        detections = [{"class_id": cl, "score": .92, "xyxy": list(box)} for cl, box in labels]
        q = image_quality(im)
        result = decide(detections, q, dict(DEFAULT))
        record = dict(result, case=name, detections=detections, quality=q, config=DEFAULT,
                      source_type="synthetic_fixed_candidates_NOT_YOLO", created_utc=utc_now())
        out = save_record("results/demo", im, record)
        outputs.append({"case": name, **result, "path": str(out)})
    result = decide([], {"readable": False})
    out = save_record("results/demo", None, dict(result, case="unreadable", detections=[],
            quality={"readable": False}, source_type="synthetic_error_case"))
    outputs.append({"case": "unreadable", **result, "path": str(out)})
    (root / "demo_results.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(rows), "groups": 12, "cases": outputs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
