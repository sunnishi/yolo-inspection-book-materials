"""Deterministic teaching policy. No camera, GPU or PLC side effects."""
from __future__ import annotations
import math

CLASSES = {0: "part", 1: "connector", 2: "defect"}
DEFAULT = {
    "schema_version": 1, "width": 640, "height": 480,
    "candidate_conf": 0.10, "part_conf": 0.70,
    "connector_conf": 0.65, "defect_review": 0.25,
    "defect_ng": 0.60, "mean_min": 40.0, "mean_max": 230.0,
    "std_min": 5.0, "saturated_max": 0.20,
    "part_area_min": 0.15, "part_area_max": 0.85,
    "center_tolerance": 0.20,
}


def validate_config(c):
    if set(c) != set(DEFAULT):
        raise ValueError("configuration keys do not match schema")
    for key, value in c.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("non-numeric configuration: " + key)
        if not math.isfinite(value):
            raise ValueError("non-finite configuration: " + key)
    if c["schema_version"] != 1:
        raise ValueError("unsupported schema_version")
    for key in ("width", "height"):
        if not isinstance(c[key], int) or c[key] <= 0:
            raise ValueError("invalid image size")
    if not (0 <= c["candidate_conf"] < c["defect_review"]
            < c["defect_ng"] <= 1):
        raise ValueError("invalid defect thresholds")
    for key in ("part_conf", "connector_conf"):
        if not c["candidate_conf"] < c[key] <= 1:
            raise ValueError("invalid acceptance threshold")
    if not 0 <= c["mean_min"] < c["mean_max"] <= 255:
        raise ValueError("invalid brightness limits")
    if not (0 <= c["std_min"] <= 128 and 0 <= c["saturated_max"] <= 1):
        raise ValueError("invalid image quality limits")
    if not 0 < c["part_area_min"] < c["part_area_max"] <= 1:
        raise ValueError("invalid area limits")
    if not 0 < c["center_tolerance"] <= 0.5:
        raise ValueError("invalid center tolerance")
    return c


def decision(status, reason):
    return {"status": status, "reason": reason}


def decide(detections, quality, config=None):
    c = validate_config(dict(DEFAULT) if config is None else config)
    if not isinstance(quality, dict) or quality.get("readable") is not True:
        return decision("ERROR", "IMAGE_UNREADABLE")
    if any(type(quality.get(k)) is not int or quality[k] != c[k]
           for k in ("width", "height")):
        return decision("ERROR", "IMAGE_SIZE")
    for key in ("mean", "std", "saturated_fraction"):
        x = quality.get(key)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not -255 <= x <= 255:
            return decision("ERROR", "QUALITY_INVALID")
    if not (0 <= quality["mean"] <= 255 and 0 <= quality["std"] <= 128
            and 0 <= quality["saturated_fraction"] <= 1):
        return decision("ERROR", "QUALITY_INVALID")
    if not isinstance(detections, (list, tuple)):
        return decision("ERROR", "DETECTION_INVALID")
    clean = []
    try:
        for d in detections:
            cl, score, box = d["class_id"], d["score"], d["xyxy"]
            if isinstance(cl, bool) or not isinstance(cl, int) or cl not in CLASSES:
                return decision("ERROR", "CLASS_INVALID")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                return decision("ERROR", "DETECTION_INVALID")
            vals = [score, *box]
            if any(isinstance(x, bool) or
                    not isinstance(x, (int, float)) or not math.isfinite(x) for x in vals):
                return decision("ERROR", "DETECTION_INVALID")
            x1, y1, x2, y2 = box
            if not (0 <= score <= 1 and 0 <= x1 < x2 <= c["width"]
                    and 0 <= y1 < y2 <= c["height"]):
                return decision("ERROR", "DETECTION_INVALID")
            if score >= c["candidate_conf"]:
                clean.append(d)
    except (TypeError, KeyError, ValueError, OverflowError):
        return decision("ERROR", "DETECTION_INVALID")
    if quality["mean"] < c["mean_min"]:
        return decision("REVIEW", "DARK_IMAGE")
    if quality["mean"] > c["mean_max"]:
        return decision("REVIEW", "BRIGHT_IMAGE")
    if quality["std"] < c["std_min"]:
        return decision("REVIEW", "LOW_CONTRAST")
    if quality["saturated_fraction"] > c["saturated_max"]:
        return decision("REVIEW", "SATURATED_IMAGE")
    parts = [d for d in clean if d["class_id"] == 0]
    if len(parts) != 1:
        return decision("REVIEW", "PART_COUNT")
    part = parts[0]
    if part["score"] < c["part_conf"]:
        return decision("REVIEW", "PART_UNCERTAIN")
    x1, y1, x2, y2 = part["xyxy"]
    area = (x2 - x1) * (y2 - y1) / (c["width"] * c["height"])
    if not c["part_area_min"] <= area <= c["part_area_max"]:
        return decision("REVIEW", "PART_GEOMETRY")
    if (abs((x1 + x2) / 2 / c["width"] - 0.5) > c["center_tolerance"]
            or abs((y1 + y2) / 2 / c["height"] - 0.5) > c["center_tolerance"]):
        return decision("REVIEW", "PART_POSITION")
    others = [d for d in clean if d["class_id"] != 0]
    for d in others:
        a, b, e, f = d["xyxy"]
        if not (x1 <= (a + e) / 2 <= x2 and y1 <= (b + f) / 2 <= y2):
            return decision("REVIEW", "CANDIDATE_OUTSIDE_PART")
    connectors = [d for d in others if d["class_id"] == 1]
    if len(connectors) != 1 or connectors[0]["score"] < c["connector_conf"]:
        return decision("REVIEW", "CONNECTOR_UNCERTAIN")
    a, b, e, f = connectors[0]["xyxy"]
    if not (x1 <= a and y1 <= b and e <= x2 and f <= y2):
        return decision("REVIEW", "CONNECTOR_EXTENT")
    defects = [d for d in others if d["class_id"] == 2]
    if any(d["score"] >= c["defect_ng"] for d in defects):
        return decision("NG", "DEFECT_HIGH")
    if any(d["score"] >= c["defect_review"] for d in defects):
        return decision("REVIEW", "DEFECT_UNCERTAIN")
    return decision("OK", "RULES_SATISFIED")
