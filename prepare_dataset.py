"""Strict manifest validation, group split and immutable output directory."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import hashlib
import csv
import json
import math
import random
import shutil
import yaml
from PIL import Image
from evidence import sha256
from policy import CLASSES


def inside(root, value):
    p = (root / value).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError("path escapes dataset root: " + value)
    return p


def check_label(path):
    boxes, seen = [], set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{lineno}: expected 5 values")
        cl = int(fields[0])
        x, y, w, h = map(float, fields[1:])
        if cl not in CLASSES or not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"{path}:{lineno}: invalid class or finite number")
        if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x-w/2 <= x+w/2 <= 1
                and 0 <= y-h/2 <= y+h/2 <= 1):
            raise ValueError(f"{path}:{lineno}: box outside image")
        item = (cl, x, y, w, h)
        if item in seen:
            raise ValueError(f"{path}:{lineno}: duplicate box")
        seen.add(item); boxes.append(item)
    return boxes


def prepare(root, manifest, out, seed=42):
    root, manifest, out = Path(root).resolve(), Path(manifest), Path(out).resolve()
    if out.exists():
        raise ValueError(f"output exists: {out}; choose a new name such as dataset_v2")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"image", "label", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("manifest needs image,label,group")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("duplicate manifest headers")
        rows = list(reader)
    checked, paths = [], set()
    for n, row in enumerate(rows, 2):
        if None in row or not row["image"] or not row["label"]:
            raise ValueError(f"row {n}: invalid manifest row")
        group = row.get("group")
        if not group or group.strip() != group:
            raise ValueError(f"row {n}: invalid group or surrounding whitespace: {group!r}")
        image, label = inside(root, row["image"]), inside(root, row["label"])
        if image in paths:
            raise ValueError("duplicate image in manifest")
        paths.add(image)
        with Image.open(image) as im:
            im.load()
            rgb = im.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            if im.width <= 0 or im.height <= 0:
                raise ValueError("invalid image size")
        boxes = check_label(label)
        checked.append(dict(row, image_path=image, label_path=label,
                            pixel_hash=digest, image_hash=sha256(image), label_hash=sha256(label), boxes=boxes))
    groups = sorted({r["group"] for r in checked})
    if len(groups) < 5:
        raise ValueError("need at least five independent groups for this example")
    random.Random(seed).shuffle(groups)
    n_val = n_test = max(1, round(len(groups) * .2))
    mapping = {g: ("test" if i < n_test else "val" if i < n_test+n_val else "train")
               for i, g in enumerate(groups)}
    hashes = defaultdict(set)
    counts = {s: Counter() for s in ("train", "val", "test")}
    image_counts, negative_counts = Counter(), Counter()
    for r in checked:
        s = mapping[r["group"]]
        hashes[r["image_hash"]].add(s)
        hashes[r["pixel_hash"]].add(s)
        counts[s].update(str(b[0]) for b in r["boxes"])
        image_counts[s] += 1
        negative_counts[s] += not r["boxes"]
    if any(len(s) > 1 for s in hashes.values()):
        raise ValueError("identical image content crosses split boundary")
    for split in counts:
        if any(counts[split][str(cl)] == 0 for cl in CLASSES):
            raise ValueError(f"missing required class in {split}; collect independent data")
    out.mkdir(parents=True)
    manifest_rows = []
    for i, r in enumerate(checked):
        split = mapping[r["group"]]
        stem = f"{i:06d}_{r['image_hash'][:12]}"
        ip = Path("images") / split / (stem + r["image_path"].suffix.lower())
        lp = Path("labels") / split / (stem + ".txt")
        (out / ip.parent).mkdir(parents=True, exist_ok=True)
        (out / lp.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["image_path"], out / ip)
        shutil.copy2(r["label_path"], out / lp)
        manifest_rows.append({"image": str(ip), "label": str(lp), "group": r["group"],
            "split": split, "source_image": r["image"], "image_sha256": r["image_hash"], "rgb_sha256": r["pixel_hash"],
            "label_sha256": r["label_hash"]})
    with (out / "split_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=manifest_rows[0].keys()); w.writeheader(); w.writerows(manifest_rows)
    data = {"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test", "names": CLASSES}
    (out / "dataset.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    summary = {"seed": seed, "group_assignment": mapping, "image_counts": dict(image_counts),
               "object_counts": counts, "negative_image_counts": dict(negative_counts),
               "leakage_check": "file and decoded RGB hashes; not near duplicates"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True); p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    print(json.dumps(prepare(a.root, a.manifest, a.out, a.seed), indent=2))
