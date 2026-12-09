"""PyTorchの重み（.pt）とONNXへ変換したモデルで、同じ画像の候補・判定・処理時間を比べる。

使い方:
  python onnx_compare.py --model runs/baseline/weights/best.pt --images dataset/images/test --out results/onnx_compare.json
  （.onnx が無ければ、同じフォルダーに書き出してから比べる）
  --rect を付けると、.pt 側だけ入力の形を画像に合わせる既定の動き（rect=True）で比べる。
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from evidence import image_quality, read_image
from policy import decide, validate_config


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def predict(model, im, conf, rect):
    t = time.perf_counter()
    r = model.predict(im, imgsz=640, conf=conf, device="cpu", rect=rect, verbose=False)[0]
    ms = (time.perf_counter() - t) * 1000
    b = r.boxes
    dets = [{"class_id": int(c), "score": float(s), "xyxy": [float(v) for v in xy]}
            for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]
    return ms, dets


def summary(values):
    v = sorted(values)
    return {"n": len(v), "median_ms": round(statistics.median(v), 1),
            "p95_ms": round(v[int(0.95 * (len(v) - 1))], 1), "max_ms": round(v[-1], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--rect", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    validate_config(cfg)
    pt = Path(a.model)
    onnx = pt.with_suffix(".onnx")
    m = YOLO(str(pt))
    if not onnx.is_file():
        onnx = Path(m.export(format="onnx", imgsz=640, dynamic=False))
    mo = YOLO(str(onnx), task="detect")
    images = sorted(Path(a.images).glob("*.png"))
    if not images:
        raise SystemExit("no png images")
    rows, t_pt, t_onnx = [], [], []
    for p in images:
        im = read_image(p)
        q = image_quality(im)
        for _ in range(a.repeat):
            ms_a, da = predict(m, im, cfg["candidate_conf"], a.rect)
            ms_b, db = predict(mo, im, cfg["candidate_conf"], False)
            t_pt.append(ms_a); t_onnx.append(ms_b)
        sa, sb = decide(da, q, cfg), decide(db, q, cfg)
        strong_a = [d for d in da if d["score"] >= cfg["defect_review"]]
        strong_b = [d for d in db if d["score"] >= cfg["defect_review"]]
        diff, unmatched = 0.0, 0
        for d in strong_a:
            cand = [(iou(d["xyxy"], e["xyxy"]), e) for e in strong_b if e["class_id"] == d["class_id"]]
            best = max(cand, default=(0.0, None), key=lambda t: t[0])
            if best[0] < 0.9:
                unmatched += 1
            else:
                diff = max(diff, abs(d["score"] - best[1]["score"]))
        rows.append({"image": p.name, "pt": f'{sa["status"]}/{sa["reason"]}',
                     "onnx": f'{sb["status"]}/{sb["reason"]}',
                     "candidates_pt": len(strong_a), "candidates_onnx": len(strong_b),
                     "unmatched": unmatched, "max_score_diff": round(diff, 4)})
    out = {"pt_rect": a.rect, "images": len(images), "same_status": sum(r["pt"] == r["onnx"] for r in rows),
           "max_score_diff": max(r["max_score_diff"] for r in rows),
           "pt_time": summary(t_pt), "onnx_time": summary(t_onnx), "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
