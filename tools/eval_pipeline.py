#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified non-mAP hard-core evaluator for E0 / E1 / E2 pipelines.

Computes (and writes ``eval_report.json`` / ``eval_report.md``):
  1. Original-image-coordinate 4-point localization: MPE, P50/P90/P95/P99 px,
     PCK@1px / PCK@2px, per-edge systematic bias (top/right/bottom/left), plus
     stratified MPE by width bucket / side aspect / dual-plate.
  2. Keypoint ordering errors: 90/180/270 cyclic permutation and non-clockwise
     winding error rate (independent detector, target 0.0%).
  3. Stratified recall: apparent width buckets (<30 / 30-60 / 60-100 / >100 px),
     side-view aspect (<0.65 vs >=0.65), and dual-plate simultaneous recall.
  4. Semantic & color metrics: digit Macro-F1, color error rate, Unknown/Background
     false acceptance, readability rejection coverage vs accepted accuracy.
  5. End-to-end latency benchmark on the current device (warmup-excluded p50/p95/p99).

GT / prediction schema
----------------------
GT ``--gt``:
    * Stage1 export directory or ``instance_meta.json``:
        {"frames": [{"frame_id","width","height","split","instances":[
            {"quad_px": [[x,y]*4], "color": "red", "identity": "d1",
             "validity": 1|"armor", "readability": 1|"readable",
             "display": 0|"normal", "orientation": 0|"0deg"}]}]}
    * or generic JSON/JSONL with ``frames`` (bootstrap_annotations.jsonl is converted).
GT samples ``--gt-samples`` (optional): ``stage2_manifest.jsonl`` with roi_id +
    validity/readability/identity/color/display/orientation + split.
Predictions ``--pred``: JSON/JSONL with ``frames`` (same shape as GT, attributes
    required for semantic metrics) and/or ``samples`` list; ``--pred-samples`` optional.
    Missing prediction attributes default to: validity=armor, readability=readable,
    color=grey_off, identity=unknown, display=normal, orientation=0deg.
Integer identity/color values in predictions are class IDs from labels.py; string
names ("red", "d3", "unknown", ...) are recommended.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np

from armor_vision.labels import (
    COLOR_NAMES,
    COLOR_TO_ID,
    DISPLAY_NAMES,
    DISPLAY_TO_ID,
    IDENTITY_NAMES,
    IDENTITY_TO_ID,
    ORIENTATION_NAMES,
    ORIENTATION_TO_ID,
    READABILITY_NAMES,
    READABILITY_TO_ID,
    VALIDITY_NAMES,
    VALIDITY_TO_ID,
    identity_from_digit,
    norm_color_name,
    norm_display,
    norm_identity_name,
    norm_orientation,
    norm_readability,
    norm_validity,
)

TOOL_VERSION = "0.3.0"
EDGE_NAMES: Tuple[str, ...] = ("top", "right", "bottom", "left")  # P0-P1, P1-P2, P2-P3, P3-P0
WIDTH_BUCKETS: Tuple[str, ...] = ("<30", "30-60", "60-100", ">100")
ASPECT_BUCKETS: Tuple[str, ...] = ("side_lt_0.65", "frontal_ge_0.65")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def polygon_signed_area(pts: np.ndarray) -> float:
    x = np.asarray(pts, dtype=np.float64)[:, 0]
    y = np.asarray(pts, dtype=np.float64)[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def quad_apparent_wh(quad: np.ndarray) -> Tuple[float, float]:
    p = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    w = 0.5 * (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[3]))
    h = 0.5 * (np.linalg.norm(p[3] - p[0]) + np.linalg.norm(p[2] - p[1]))
    return float(w), float(h)


def width_bucket_of(width_px: float) -> str:
    if width_px < 30.0:
        return "<30"
    if width_px < 60.0:
        return "30-60"
    if width_px < 100.0:
        return "60-100"
    return ">100"


def aspect_bucket_of(aspect: float) -> str:
    return "side_lt_0.65" if aspect < 0.65 else "frontal_ge_0.65"


def polygon_iou(q1: Optional[np.ndarray], q2: Optional[np.ndarray]) -> float:
    if q1 is None or q2 is None:
        return 0.0
    a1 = abs(polygon_signed_area(q1))
    a2 = abs(polygon_signed_area(q2))
    if a1 <= 1e-6 or a2 <= 1e-6:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(q1.astype(np.float32), q2.astype(np.float32))
        inter = max(0.0, float(inter))
    except Exception:
        inter = 0.0
    if inter <= 0.0:
        # bbox fallback IoU for non-convex / bow-tie predictions
        b1 = [float(q1[:, 0].min()), float(q1[:, 1].min()), float(q1[:, 0].max()), float(q1[:, 1].max())]
        b2 = [float(q2[:, 0].min()), float(q2[:, 1].min()), float(q2[:, 0].max()), float(q2[:, 1].max())]
        ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
        bi = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        inter = bi if bi > 0 else 0.0
        union = a1 + a2 - bi
        return float(max(0.0, min(1.0, bi / union))) if union > 0 else 0.0
    union = a1 + a2 - inter
    return float(max(0.0, min(1.0, inter / union))) if union > 0 else 0.0


def is_clockwise_convex_quad(quad: np.ndarray) -> bool:
    p = np.asarray(quad, dtype=np.float64)
    if p.shape != (4, 2) or not np.all(np.isfinite(p)):
        return False
    if polygon_signed_area(p) <= 1e-6:
        return False
    for i in range(4):
        v1 = p[i] - p[(i - 1) % 4]
        v2 = p[(i + 1) % 4] - p[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            return False
        sin_turn = float(v1[0] * v2[1] - v1[1] * v2[0]) / (n1 * n2)
        if sin_turn <= 1e-6:
            return False
    return True


def cyclic_shift_between(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, List[float]]:
    """Find cyclic shift s minimizing mean ||pred[k] - gt[(k+s)%4]||; return (best_s, distances)."""
    dists: List[float] = []
    for s in range(4):
        d = float(np.mean([np.linalg.norm(pred[k] - gt[(k + s) % 4]) for k in range(4)]))
        dists.append(d)
    best_s = int(np.argmin(dists))
    return best_s, dists


def _percentiles(vals: Sequence[float], pcts: Sequence[float]) -> Dict[str, Optional[float]]:
    if len(vals) == 0:
        return {"count": 0, **{f"p{int(p)}": None for p in pcts}}
    arr = np.asarray(vals, dtype=np.float64)
    return {"count": int(len(arr)), **{f"p{int(p)}": round(float(np.percentile(arr, p)), 4) for p in pcts}}


def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
    if len(vals) == 0:
        return None
    return round(float(np.mean(vals)), 4)


# ---------------------------------------------------------------------------
# Normalization / loading
# ---------------------------------------------------------------------------

def _parse_points(raw: Any) -> Optional[np.ndarray]:
    if raw is None:
        return None
    try:
        p = np.asarray(raw, dtype=np.float64)
    except Exception:
        return None
    if p.shape != (4, 2) or not np.all(np.isfinite(p)):
        return None
    return p


def _norm_pred_identity(value: Any, explicit_name: Any = None) -> str:
    if explicit_name is not None:
        return norm_identity_name(explicit_name)
    if isinstance(value, str):
        return norm_identity_name(value)
    if isinstance(value, (int, np.integer)):
        v = int(value)
        if 0 <= v < len(IDENTITY_NAMES):
            return IDENTITY_NAMES[v]
        return "unknown"
    return "unknown"


def _norm_pred_color(value: Any, explicit_name: Any = None) -> str:
    if explicit_name is not None:
        return norm_color_name(explicit_name)
    if isinstance(value, str):
        return norm_color_name(value)
    if isinstance(value, (int, np.integer)):
        v = int(value)
        if 0 <= v < len(COLOR_NAMES):
            return COLOR_NAMES[v]
        return "grey_off"
    return "grey_off"


def _norm_gt_identity(value: Any, explicit_name: Any = None) -> str:
    if explicit_name is not None:
        return norm_identity_name(explicit_name)
    if isinstance(value, (int, np.integer)):
        # GT manifest/annotations use integer identity class id when identity_id present;
        # if only a raw digit is available it goes through rec 'digit' conversion.
        v = int(value)
        if 0 <= v < len(IDENTITY_NAMES):
            return IDENTITY_NAMES[v]
        return identity_from_digit(v)
    return norm_identity_name(value)


def _normalize_frame_instance(inst: Dict[str, Any], is_pred: bool) -> Optional[Dict[str, Any]]:
    quad = _parse_points(inst.get("quad_px", inst.get("quad")))
    if is_pred:
        validity = norm_validity(inst.get("validity", "armor")) if "validity" in inst else 1
        readability = norm_readability(inst.get("readability", "readable")) if "readability" in inst else 1
        identity = _norm_pred_identity(inst.get("identity", "unknown"), inst.get("identity_name"))
        color = _norm_pred_color(inst.get("color", "grey_off"), inst.get("color_name"))
        display = norm_display(inst.get("display", "normal"))
        orientation = norm_orientation(inst.get("orientation", "0deg"))
    else:
        validity = norm_validity(inst.get("validity", "armor")) if "validity" in inst else 1
        readability = norm_readability(inst.get("readability", "readable")) if "readability" in inst else 1
        if "identity" in inst:
            identity = _norm_gt_identity(inst.get("identity"), inst.get("identity_name"))
        elif "identity_name" in inst:
            identity = norm_identity_name(inst.get("identity_name"))
        else:
            identity = "unknown"
        color = _norm_pred_color(inst.get("color", "grey_off"), inst.get("color_name")) if ("color_name" in inst or "color" in inst) else "grey_off"
        display = norm_display(inst.get("display", "normal"))
        orientation = norm_orientation(inst.get("orientation", "0deg"))
    return {
        "quad_px": quad,
        "validity": int(validity),
        "readability": int(readability),
        "identity": identity,
        "color": color,
        "display": display,
        "orientation": orientation,
        "score": inst.get("score"),
        "instance_id": inst.get("instance_id"),
    }


def _read_json_or_jsonl(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return {"frames": [], "samples": []}
    if path.suffix.lower() == ".jsonl" or (not stripped.startswith("{") and not stripped.startswith("[")):
        rows = []
        for line_no, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception as e:
                raise RuntimeError(f"{path}:{line_no} JSON 解析失败: {e}") from e
        return _unpack_records(rows)
    obj = json.loads(text)
    if isinstance(obj, list):
        return _unpack_records(obj)
    if isinstance(obj, dict):
        out: Dict[str, Any] = {"frames": [], "samples": []}
        if "frames" in obj and isinstance(obj["frames"], list):
            out["frames"].extend(obj["frames"])
        if "samples" in obj and isinstance(obj["samples"], list):
            out["samples"].extend(obj["samples"])
        if not out["frames"] and not out["samples"]:
            # single frame or single sample dict
            if "instances" in obj:
                out["frames"].append(obj)
            elif "roi_id" in obj or "validity" in obj:
                out["samples"].append(obj)
        return out
    raise RuntimeError(f"无法解析输入文件: {path}")


def _unpack_records(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"frames": [], "samples": []}
    for r in rows:
        if not isinstance(r, dict):
            continue
        if "instances" in r:
            out["frames"].append(r)
        elif "roi_id" in r or ("sample_kind" in r) or ("validity" in r and "frame_id" not in r):
            out["samples"].append(r)
        elif "frame_id" in r and "roi_id" not in r:
            # frame-level prediction with instances field expected; tolerate empty
            out["frames"].append(r)
        else:
            out["samples"].append(r)
    return out


def _bootstrap_annotations_to_frames(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    frames: List[Dict[str, Any]] = []
    for r in records:
        insts: List[Dict[str, Any]] = []
        blur = r.get("blur_score")
        for it in r.get("instances", []) or []:
            if not it.get("quad_valid") or not it.get("quad_px"):
                continue
            if str(it.get("tier")) == "ignore":
                continue
            quad = np.asarray(it["quad_px"], dtype=np.float64)
            w, h = quad_apparent_wh(quad)
            readability = 0 if (w / max(h, 1e-6) < 0.55 or (blur is not None and float(blur) < 15.0)) else 1
            insts.append({
                "quad_px": it["quad_px"],
                "color": norm_color_name(r.get("color")),
                "identity": identity_from_digit(r.get("digit")),
                "validity": 1,
                "readability": readability,
                "display": 0,
                "orientation": 0,
                "tier": it.get("tier"),
            })
        if insts:
            frames.append({
                "frame_id": r["frame_id"],
                "width": int(r.get("image_width", 3840)),
                "height": int(r.get("image_height", 2160)),
                "split": r.get("video_holdout_split"),
                "instances": insts,
            })
    return frames


def load_gt_frames(path: Path, split_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path)
    if p.is_dir():
        cand = p / "instance_meta.json"
        if not cand.is_file():
            raise FileNotFoundError(f"GT 目录中未找到 instance_meta.json: {p}")
        p = cand
    if p.name == "bootstrap_annotations.jsonl":
        records = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        frames = _bootstrap_annotations_to_frames(records)
    else:
        data = _read_json_or_jsonl(p)
        frames = data["frames"]
        # If a stage1 instance_meta was loaded from a directory, split info lives in frames
        # Generic JSONL of bootstrap-like frame records (has instances with quad_valid)
        converted: List[Dict[str, Any]] = []
        for fr in frames:
            if "instances" not in fr:
                continue
            insts_out: List[Dict[str, Any]] = []
            for it in fr.get("instances", []) or []:
                if "quad_px" not in it and "quad" not in it:
                    continue
                if it.get("tier") == "ignore":
                    continue
                norm = _normalize_frame_instance(it, is_pred=False)
                if norm is None:
                    continue
                # handle bootstrap-style instances that only had quad_valid marker
                if norm["quad_px"] is None or it.get("quad_valid") is False:
                    continue
                insts_out.append(norm)
            if insts_out:
                converted.append({
                    "frame_id": str(fr.get("frame_id")),
                    "width": int(fr.get("width", fr.get("image_width", 3840))),
                    "height": int(fr.get("height", fr.get("image_height", 2160))),
                    "split": fr.get("split", fr.get("video_holdout_split")),
                    "instances": [
                        {**it, "identity": _norm_gt_identity_from_meta(it, fr)}
                        for it in insts_out
                    ],
                })
        frames = converted
    if split_filter and split_filter != "all":
        frames = [fr for fr in frames if fr.get("split") in (None, split_filter)]
        # strict: when split field exists and differs we already filtered; frames lacking split kept only if filter is all?
        frames = [fr for fr in frames if fr.get("split") == split_filter or fr.get("split") is None]
    # assign instance_id and validate
    out: List[Dict[str, Any]] = []
    for fr in frames:
        insts: List[Dict[str, Any]] = []
        for k, it in enumerate(fr.get("instances", []) or []):
            if it.get("quad_px") is None:
                continue
            if int(it.get("validity", 1)) != 1:
                continue
            inst = dict(it)
            inst["instance_id"] = k
            insts.append(inst)
        if not insts:
            continue
        out.append({
            "frame_id": str(fr["frame_id"]),
            "width": int(fr.get("width", 3840)),
            "height": int(fr.get("height", 2160)),
            "split": fr.get("split") or fr.get("video_holdout_split"),
            "instances": insts,
        })
    return out


def _norm_gt_identity_from_meta(inst: Dict[str, Any], frame: Dict[str, Any]) -> str:
    if "identity_name" in inst:
        return norm_identity_name(inst["identity_name"])
    if "identity" in inst and not isinstance(inst["identity"], (int, np.integer)):
        return norm_identity_name(inst["identity"])
    if "identity" in inst and isinstance(inst["identity"], (int, np.integer)) and "identity_id" in inst:
        v = int(inst["identity"])
        return IDENTITY_NAMES[v] if 0 <= v < len(IDENTITY_NAMES) else "unknown"
    if frame.get("digit") is not None:
        return identity_from_digit(frame.get("digit"))
    if "identity" in inst:
        return _norm_gt_identity(inst["identity"])
    return "unknown"


def load_pred_frames(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    data = _read_json_or_jsonl(Path(path))
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for fr in data["frames"]:
        fid = str(fr.get("frame_id"))
        insts: List[Dict[str, Any]] = []
        for it in fr.get("instances", []) or []:
            norm = _normalize_frame_instance(it, is_pred=True)
            if norm is not None:
                insts.append(norm)
        by_id[fid] = insts
    return by_id


def load_samples(path: Path, is_pred: bool) -> List[Dict[str, Any]]:
    data = _read_json_or_jsonl(Path(path))
    rows = data["samples"]
    if not rows and data["frames"]:
        # A stage2 manifest passed as GT: every line has roi_id -> already samples via JSONL
        rows = []
    out: List[Dict[str, Any]] = []
    for r in rows:
        roi_id = str(r.get("roi_id") or r.get("sample_id") or "")
        if not roi_id:
            continue
        if is_pred:
            item = {
                "roi_id": roi_id,
                "frame_id": r.get("frame_id"),
                "split": r.get("split"),
                "validity": norm_validity(r.get("validity", "armor")) if "validity" in r else 1,
                "readability": norm_readability(r.get("readability", "readable")) if "readability" in r else 1,
                "identity": _norm_pred_identity(r.get("identity", "unknown"), r.get("identity_name")),
                "color": _norm_pred_color(r.get("color", "grey_off"), r.get("color_name")),
                "display": norm_display(r.get("display", "normal")),
                "orientation": norm_orientation(r.get("orientation", "0deg")),
            }
        else:
            validity = norm_validity(r["validity"]) if "validity" in r else 1
            readability = norm_readability(r["readability"]) if "readability" in r else 1
            if "identity_name" in r:
                identity = norm_identity_name(r["identity_name"])
            elif "identity" in r:
                identity = _norm_gt_identity(r["identity"])
            else:
                identity = "unknown"
            color = norm_color_name(r.get("color_name")) if "color_name" in r else (
                COLOR_NAMES[int(r["color"])] if isinstance(r.get("color"), (int, np.integer)) and 0 <= int(r["color"]) < len(COLOR_NAMES)
                else norm_color_name(r.get("color"))
            )
            item = {
                "roi_id": roi_id,
                "frame_id": r.get("frame_id"),
                "split": r.get("split"),
                "sample_kind": r.get("sample_kind"),
                "validity": validity,
                "readability": readability,
                "identity": identity,
                "color": color,
                "display": norm_display(r.get("display", "normal")),
                "orientation": norm_orientation(r.get("orientation", "0deg")),
            }
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Evaluation core
# ---------------------------------------------------------------------------

def compute_semantic_metrics(armor_items: List[Dict[str, Any]], background_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """armor_items entries: {gt_*, pred_*} ; background_items entries: {pred_validity,...}."""
    n_armor = len(armor_items)
    # digit macro-F1 on GT-readable armor
    readable_items = [it for it in armor_items if int(it["gt_readability"]) == 1]
    y_true = [it["gt_identity"] for it in readable_items]
    y_pred = [it["pred_identity"] for it in readable_items]
    per_class_f1: Dict[str, Optional[float]] = {}
    present = sorted(set(y_true))
    for c in present:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        per_class_f1[c] = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) > 0 else 0.0
    digit_macro_f1 = round(float(np.mean(list(per_class_f1.values()))), 4) if per_class_f1 else None
    digit_acc = round(sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true), 4) if y_true else None

    # color error rate on armor items with known GT color
    color_eval = [it for it in armor_items if it.get("gt_color") in COLOR_TO_ID]
    color_err = (
        round(sum(1 for it in color_eval if it["pred_color"] != it["gt_color"]) / len(color_eval), 4)
        if color_eval else None
    )
    color_acc = round(1.0 - color_err, 4) if color_err is not None else None

    # background false acceptance (GT validity==background but pred validity==armor)
    bg_fa = (
        round(sum(1 for it in background_items if int(it["pred_validity"]) == 1) / len(background_items), 4)
        if background_items else None
    )
    # unknown armor false acceptance (GT identity unknown but predicted as known digit)
    unknown_items = [it for it in armor_items if it.get("gt_identity") == "unknown"]
    unknown_fa = (
        round(sum(1 for it in unknown_items if it["pred_identity"] != "unknown") / len(unknown_items), 4)
        if unknown_items else None
    )
    if (len(background_items) + len(unknown_items)) > 0:
        n_false = sum(1 for it in background_items if int(it["pred_validity"]) == 1) + sum(
            1 for it in unknown_items if it["pred_identity"] != "unknown"
        )
        combined_fa = round(n_false / float(len(background_items) + len(unknown_items)), 4)
    else:
        combined_fa = None

    # readability rejection coverage vs accepted accuracy
    unreadable = [it for it in armor_items if int(it["gt_readability"]) == 0]
    rejection_cov = (
        round(sum(1 for it in unreadable if int(it["pred_readability"]) == 0) / len(unreadable), 4)
        if unreadable else None
    )
    accepted = [it for it in readable_items if int(it["pred_readability"]) == 1]
    accepted_acc = (
        round(sum(1 for it in accepted if it["pred_identity"] == it["gt_identity"]) / len(accepted), 4)
        if accepted else None
    )
    accept_coverage = round(len(accepted) / len(readable_items), 4) if readable_items else None
    return {
        "digit_macro_f1": digit_macro_f1,
        "digit_accuracy": digit_acc,
        "digit_per_class_f1": per_class_f1,
        "color_error_rate": color_err,
        "color_accuracy": color_acc,
        "background_false_acceptance_rate": bg_fa,
        "background_fp_rate": bg_fa,
        "unknown_false_acceptance_rate": unknown_fa,
        "unknown_or_background_false_acceptance_rate": combined_fa,
        "readability_rejection_coverage": rejection_cov,
        "readability_accepted_accuracy": accepted_acc,
        "readability_accept_coverage": accept_coverage,
        "counts": {
            "armor_items": n_armor,
            "readable_gt_items": len(readable_items),
            "unreadable_gt_items": len(unreadable),
            "color_items": len(color_eval),
            "background_items": len(background_items),
            "unknown_armor_items": len(unknown_items),
            "accepted_readable_items": len(accepted),
        },
    }


def evaluate_predictions(
    gt_frames: List[Dict[str, Any]],
    pred_frames: Dict[str, List[Dict[str, Any]]],
    gt_samples: List[Dict[str, Any]],
    pred_samples: Dict[str, Dict[str, Any]],
    split_filter: str = "all",
    iou_thresh: float = 0.5,
) -> Dict[str, Any]:
    point_errors: List[float] = []
    matched_pairs = 0
    gt_total = 0
    unmatched_pred = 0
    # stratifications
    bucket_stats: Dict[str, Dict[str, float]] = {
        b: {"gt": 0, "matched": 0, "err_sum": 0.0, "err_n": 0} for b in WIDTH_BUCKETS
    }
    aspect_stats: Dict[str, Dict[str, float]] = {
        b: {"gt": 0, "matched": 0, "err_sum": 0.0, "err_n": 0} for b in ASPECT_BUCKETS
    }
    dual_frames = 0
    dual_all_recalled = 0
    dual_gt_instances = 0
    dual_matched = 0
    dual_err_sum = 0.0
    dual_err_n = 0
    edge_bias_sums = {name: 0.0 for name in EDGE_NAMES}
    edge_bias_n = 0
    order_errors_cells: Dict[str, float] = {}

    # keypoint ordering stats
    pred_instances_evaluated = 0
    winding_errors = 0
    permutation_errors = 0
    shift_hist: Counter = Counter()
    matched_for_order = 0
    frame_armor_items: List[Dict[str, Any]] = []
    unmatched_gt = 0

    for fr in gt_frames:
        if split_filter != "all" and fr.get("split") not in (None, split_filter):
            continue
        fid = str(fr["frame_id"])
        gts = [it for it in fr.get("instances", []) if int(it.get("validity", 1)) == 1 and it.get("quad_px") is not None]
        if not gts:
            continue
        preds = pred_frames.get(fid, [])
        # Pred instances with 4 numeric points participate in geometry/order checks
        pred_geom = [p for p in preds if p.get("quad_px") is not None]
        pred_non_geom = [p for p in preds if p.get("quad_px") is None]
        # ordering checks on every geometric prediction instance
        for p in pred_geom:
            pred_instances_evaluated += 1
            p["_winding_ok"] = is_clockwise_convex_quad(p["quad_px"])
            if not p["_winding_ok"]:
                winding_errors += 1
        # pairwise IoU matching
        cand_pairs: List[Tuple[float, int, int]] = []
        for gi, g in enumerate(gts):
            for pi, p in enumerate(pred_geom):
                iou = polygon_iou(g["quad_px"], p["quad_px"])
                if iou >= iou_thresh:
                    cand_pairs.append((iou, gi, pi))
        cand_pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
        used_g: Set[int] = set()
        used_p: Set[int] = set()
        frame_matched_flags: List[bool] = [False] * len(gts)
        gt_total += len(gts)
        is_dual = len(gts) >= 2
        if is_dual:
            dual_frames += 1
            dual_gt_instances += len(gts)
        for iou, gi, pi in cand_pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            frame_matched_flags[gi] = True
            g = gts[gi]
            p = pred_geom[pi]
            gq = np.asarray(g["quad_px"], dtype=np.float64)
            pq = np.asarray(p["quad_px"], dtype=np.float64)
            matched_pairs += 1
            # ---- point errors in original coordinates ----
            per_pt = [float(np.linalg.norm(pq[k] - gq[k])) for k in range(4)]
            point_errors.extend(per_pt)
            err_mean = float(np.mean(per_pt))
            gw, gh = quad_apparent_wh(gq)
            aspect = gw / max(gh, 1e-6)
            wb = width_bucket_of(gw)
            ab = aspect_bucket_of(aspect)
            bucket_stats[wb]["gt"] += 1
            bucket_stats[wb]["matched"] += 1
            bucket_stats[wb]["err_sum"] += float(np.sum(per_pt))
            bucket_stats[wb]["err_n"] += 4
            aspect_stats[ab]["gt"] += 1
            aspect_stats[ab]["matched"] += 1
            aspect_stats[ab]["err_sum"] += float(np.sum(per_pt))
            aspect_stats[ab]["err_n"] += 4
            if is_dual:
                dual_matched += 1
                dual_err_sum += float(np.sum(per_pt))
                dual_err_n += 4
            # ---- per-edge systematic bias (outward normal of GT edge) ----
            for ei, name in enumerate(EDGE_NAMES):
                a_i, b_i = (0, 1) if name == "top" else (1, 2) if name == "right" else (2, 3) if name == "bottom" else (3, 0)
                e = gq[b_i] - gq[a_i]
                elen = float(np.linalg.norm(e))
                if elen < 1e-9:
                    continue
                n_out = np.array([e[1], -e[0]], dtype=np.float64) / elen
                gt_mid = 0.5 * (gq[a_i] + gq[b_i])
                pr_mid = 0.5 * (pq[a_i] + pq[b_i])
                signed = float((pr_mid - gt_mid) @ n_out)
                edge_bias_sums[name] += signed
            edge_bias_n += 1
            # ---- permutation (cyclic shift) check (skip non-clockwise-winding preds) ----
            if bool(p.get("_winding_ok", is_clockwise_convex_quad(pq))):
                best_s, dists = cyclic_shift_between(pq, gq)
                shift_hist[int(best_s)] += 1
                matched_for_order += 1
                if best_s != 0:
                    permutation_errors += 1
            # ---- semantic armor item ----
            frame_armor_items.append({
                "gt_identity": g["identity"],
                "pred_identity": p["identity"],
                "gt_color": g["color"],
                "pred_color": p["color"],
                "gt_readability": int(g["readability"]),
                "pred_readability": int(p["readability"]),
                "gt_validity": 1,
                "pred_validity": int(p["validity"]),
            })
        # GT instances not matched -> still count in stratified denominators
        for gi, g in enumerate(gts):
            if frame_matched_flags[gi]:
                continue
            unmatched_gt += 1
            gq = np.asarray(g["quad_px"], dtype=np.float64)
            gw, gh = quad_apparent_wh(gq)
            wb = width_bucket_of(gw)
            ab = aspect_bucket_of(gw / max(gh, 1e-6))
            bucket_stats[wb]["gt"] += 1
            aspect_stats[ab]["gt"] += 1
        # unmatched pred instances count (including semantic background predictions on frames)
        unmatched_pred += max(0, len(pred_geom) - len(used_p)) + len(pred_non_geom)
        if is_dual and all(frame_matched_flags):
            dual_all_recalled += 1
        # If preds exist without GT frame? handled outside? GT frame list drives.

    # localization aggregation
    if point_errors:
        mpe = round(float(np.mean(point_errors)), 4)
        pcts = _percentiles(point_errors, [50, 90, 95, 99])
        pck1 = round(float(np.mean(np.asarray(point_errors) <= 1.0)), 6)
        pck2 = round(float(np.mean(np.asarray(point_errors) <= 2.0)), 6)
    else:
        mpe = None
        pcts = {"count": 0, "p50": None, "p90": None, "p95": None, "p99": None}
        pck1 = None
        pck2 = None
    edge_bias = {
        name: round(edge_bias_sums[name] / edge_bias_n, 4) if edge_bias_n > 0 else None
        for name in EDGE_NAMES
    }
    edge_bias_abs = {
        name: round(abs(edge_bias[name]), 4) if edge_bias[name] is not None else None
        for name in EDGE_NAMES
    }

    def _bucket_summary(stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        res = {}
        for k, v in stats.items():
            recall = round(v["matched"] / v["gt"], 4) if v["gt"] > 0 else None
            mpe_b = round(v["err_sum"] / v["err_n"], 4) if v["err_n"] > 0 else None
            res[k] = {"gt": int(v["gt"]), "matched": int(v["matched"]), "recall": recall, "mpe_px": mpe_b}
        return res

    by_width = _bucket_summary(bucket_stats)
    by_aspect = _bucket_summary(aspect_stats)
    overall_recall = round(matched_pairs / gt_total, 4) if gt_total > 0 else None
    dual_sim_recall = round(dual_all_recalled / dual_frames, 4) if dual_frames > 0 else None

    # ordering metrics
    perm_rate = round(permutation_errors / matched_for_order, 4) if matched_for_order > 0 else None
    wind_rate = round(winding_errors / pred_instances_evaluated, 4) if pred_instances_evaluated > 0 else None
    combined_num = permutation_errors + winding_errors
    combined_rate = round(combined_num / pred_instances_evaluated, 4) if pred_instances_evaluated > 0 else None

    # semantic samples
    sample_armor_items: List[Dict[str, Any]] = []
    background_items: List[Dict[str, Any]] = []
    gt_sample_count = 0
    for s in gt_samples:
        if split_filter != "all" and s.get("split") not in (None, split_filter):
            continue
        gt_sample_count += 1
        pr = pred_samples.get(str(s["roi_id"]))
        if pr is None:
            pr = {"validity": 0, "readability": 0, "identity": "unknown", "color": "grey_off",
                  "display": "unknown", "orientation": "0deg"}
        if int(s["validity"]) == 0:
            background_items.append({"gt_validity": 0, "pred_validity": int(pr["validity"])})
        else:
            sample_armor_items.append({
                "gt_identity": s["identity"],
                "pred_identity": pr["identity"],
                "gt_color": s["color"],
                "pred_color": pr["color"],
                "gt_readability": int(s["readability"]),
                "pred_readability": int(pr["readability"]),
                "gt_validity": 1,
                "pred_validity": int(pr["validity"]),
            })
    semantic = compute_semantic_metrics(frame_armor_items + sample_armor_items, background_items)
    semantic["frame_matched_items"] = len(frame_armor_items)
    semantic["sample_armor_items"] = len(sample_armor_items)
    semantic["gt_samples_total"] = gt_sample_count
    semantic["pred_samples_total"] = len(pred_samples)

    return {
        "counts": {
            "gt_frames": len(gt_frames),
            "pred_frames": len(pred_frames),
            "gt_instances": int(gt_total),
            "matched_instances": int(matched_pairs),
            "unmatched_gt_instances": int(unmatched_gt),
            "unmatched_pred_instances": int(unmatched_pred),
            "pred_instances_with_quad": int(pred_instances_evaluated),
            "matched_for_order": int(matched_for_order),
            "gt_samples": int(gt_sample_count),
            "background_samples": len(background_items),
        },
        "localization": {
            "matched_pairs": int(matched_pairs),
            "mpe_px": mpe,
            "ae_percentiles_px": pcts,
            "pck_at_1px": pck1,
            "pck_at_2px": pck2,
            "edge_bias_px": edge_bias,
            "edge_abs_bias_px": edge_bias_abs,
            "mpe_by_width_bucket": {k: v["mpe_px"] for k, v in by_width.items()},
            "mpe_by_aspect": {k: v["mpe_px"] for k, v in by_aspect.items()},
            "mpe_dual_plate": round(dual_err_sum / dual_err_n, 4) if dual_err_n > 0 else None,
        },
        "keypoint_order": {
            "pred_instances_evaluated": int(pred_instances_evaluated),
            "matched_pairs_checked": int(matched_for_order),
            "permutation_errors": int(permutation_errors),
            "winding_errors": int(winding_errors),
            "keypoint_permutation_error_rate": perm_rate,
            "winding_error_rate": wind_rate,
            "permutation_or_winding_error_rate": combined_rate,
            "cyclic_shift_histogram": {str(k): int(shift_hist.get(k, 0)) for k in range(4)},
            "zero_error_target_passed": bool(combined_num == 0),
        },
        "stratified_recall": {
            "overall": {"gt": int(gt_total), "matched": int(matched_pairs), "recall": overall_recall},
            "by_width_bucket": by_width,
            "by_aspect": by_aspect,
            "dual_plate": {
                "frames": int(dual_frames),
                "gt_instances": int(dual_gt_instances),
                "matched_instances": int(dual_matched),
                "all_recalled_frames": int(dual_all_recalled),
                "simultaneous_recall": dual_sim_recall,
                "instance_recall": round(dual_matched / dual_gt_instances, 4) if dual_gt_instances > 0 else None,
            },
        },
        "semantic": semantic,
    }


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------

def _time_ms(fn: Any, warmup: int, iters: int) -> Dict[str, Any]:
    for _ in range(max(0, int(warmup))):
        fn()
    times: List[float] = []
    for _ in range(max(1, int(iters))):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "iters": int(len(arr)),
        "warmup": int(warmup),
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
    }


def benchmark_latency(
    iterations: int = 30,
    warmup: int = 5,
    batch_size: int = 8,
    stage2_checkpoint: Optional[str] = None,
    stage1_onnx: Optional[str] = None,
    stage1_imgsz_hw: Tuple[int, int] = (672, 896),
) -> Dict[str, Any]:
    """Measure warmup-excluded p50/p95/p99 ms on current device.

    Measures:
      - Stage 2 Tiny-CNN forward on static batch [K,3,48,48] (PyTorch on current device)
      - 4K warpPerspective for K quads -> 48x48 (OpenCV, measured on a real-shaped 4K buffer)
      - Stage 1 ONNX (onnxruntime CPU) if --stage1-onnx is provided
    e2e_ms = stage1 + warp + stage2 (when Stage 1 model is provided; otherwise
    warp + Stage 2 is reported and stage1_included=false is recorded explicitly).
    """
    out: Dict[str, Any] = {
        "iterations": int(iterations),
        "warmup": int(warmup),
        "batch_size": int(batch_size),
        "stage1_included": False,
        "stage1_onnx": str(stage1_onnx) if stage1_onnx else None,
        "stage2_checkpoint": str(stage2_checkpoint) if stage2_checkpoint else None,
        "note": "",
    }
    try:
        import torch
        from armor_vision.models.stage2_net import Stage2Net
    except Exception as e:
        out["error"] = f"torch 不可用，无法执行延迟基准: {type(e).__name__}: {e}"
        out["e2e_ms"] = {"p50": None, "p95": None, "p99": None}
        return out
    device = torch.device("cpu")
    model = Stage2Net().eval()
    if stage2_checkpoint and Path(stage2_checkpoint).is_file():
        ckpt = torch.load(str(stage2_checkpoint), map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
    model.to(device)
    dummy_x = torch.zeros(int(batch_size), 3, 48, 48, dtype=torch.float32)
    with torch.no_grad():
        stage2_stats = _time_ms(lambda: model(dummy_x), warmup, iterations)
    # warpPerspective benchmark on 4K frame with K quads
    H4, W4 = 2160, 3840
    frame = np.zeros((H4, W4, 3), dtype=np.uint8)
    quads_src = []
    for k in range(int(batch_size)):
        x0 = 400 + k * 120
        y0 = 900 + (k % 4) * 80
        quads_src.append(np.array([[x0, y0], [x0 + 80, y0], [x0 + 80, y0 + 70], [x0, y0 + 70]], dtype=np.float32))
    dst_quad = np.array([[0, 0], [47, 0], [47, 47], [0, 47]], dtype=np.float32)
    mats = [cv2.getPerspectiveTransform(q, dst_quad) for q in quads_src]

    def _warp_batch() -> None:
        for M in mats:
            _ = cv2.warpPerspective(frame, M, (48, 48), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    warp_stats = _time_ms(_warp_batch, warmup, iterations)
    stage1_stats: Optional[Dict[str, Any]] = None
    stage1_provider = ""
    sess = None
    feed: Optional[Dict[str, np.ndarray]] = None
    if stage1_onnx and Path(stage1_onnx).is_file():
        try:
            import onnxruntime as ort  # type: ignore
            so = ort.SessionOptions()
            so.intra_op_num_threads = min(4, os.cpu_count() or 1)
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(stage1_onnx), sess_options=so, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            dims = [int(d) if isinstance(d, int) and int(d) > 0 else 0 for d in inp.shape]
            if len(dims) != 4:
                dims = [1, 3, int(stage1_imgsz_hw[0]), int(stage1_imgsz_hw[1])]
            else:
                dims[0] = dims[0] or 1
                dims[1] = dims[1] or 3
                dims[2] = dims[2] or int(stage1_imgsz_hw[0])
                dims[3] = dims[3] or int(stage1_imgsz_hw[1])
            dummy_np = np.zeros(dims, dtype=np.float32)
            feed = {inp.name: dummy_np}
            stage1_stats = _time_ms(lambda: sess.run(None, feed), warmup, iterations)
            stage1_provider = f"onnxruntime CPU (intra_op_threads={so.intra_op_num_threads})"
            out["stage1_included"] = True
        except Exception as e:
            out["note"] += f" stage1 onnx 基准失败: {type(e).__name__}: {e};"
            sess = None
            feed = None
    elif stage1_onnx:
        out["note"] += f" stage1 onnx 文件不存在: {stage1_onnx};"

    # Per-iteration e2e timing (measured jointly)
    def _e2e_once() -> None:
        _warp_batch()
        with torch.no_grad():
            model(dummy_x)

    if stage1_stats is not None and sess is not None and feed is not None:
        def _e2e_full() -> None:
            sess.run(None, feed)
            _warp_batch()
            with torch.no_grad():
                model(dummy_x)

        e2e_stats = _time_ms(_e2e_full, warmup, iterations)
        out["note"] = (out["note"] + " e2e = Stage1 ONNX + warpPerspective(K) + Stage2(static batch).").strip()
    else:
        e2e_stats = _time_ms(_e2e_once, warmup, iterations)
        out["note"] = (
            out["note"]
            + " 未提供 --stage1-onnx，e2e 为 warpPerspective(K)+Stage2(static batch) 实测；"
              "传入 --stage1-onnx 可获得含检测器的完整端到端延迟。"
        ).strip()

    out.update({
        "stage1_ms": stage1_stats,
        "stage1_provider": stage1_provider or None,
        "warp_ms": warp_stats,
        "stage2_ms": stage2_stats,
        "e2e_ms": e2e_stats,
        "latency_ms": e2e_stats,
        "device": "cpu (PyTorch " + str(torch.__version__) + ")",
    })
    return out


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def render_report_md(report: Dict[str, Any]) -> str:
    loc = report["localization"]
    order = report["keypoint_order"]
    rec = report["stratified_recall"]
    sem = report["semantic"]
    lat = report["latency"]
    lines: List[str] = []
    lines.append("# ArmorVision E0/E1/E2 统一硬核评测报告 (non-mAP)")
    lines.append("")
    lines.append(f"- 工具版本: `{report['tool_version']}`")
    lines.append(f"- Run 名称: `{report['name']}` | split filter: `{report['split_filter']}` | IoU 匹配阈值: `{report['iou_threshold']}`")
    lines.append(f"- GT frames 输入: `{report['inputs']['gt']}` | Predictions: `{report['inputs']['pred']}`")
    lines.append("")
    c = report["counts"]
    lines.append(
        f"- GT 实例={c['gt_instances']}，匹配={c['matched_instances']}，漏检={c['unmatched_gt_instances']}，"
        f"未匹配预测={c['unmatched_pred_instances']}，评估预测四点实例={c['pred_instances_with_quad']}"
    )
    lines.append("")
    lines.append("## 1. 原图坐标系四点定位精度")
    lines.append("")
    ap = loc["ae_percentiles_px"]
    lines.append(f"- **MPE = {loc['mpe_px']} px** | P50={ap.get('p50')} / P90={ap.get('p90')} / P95={ap.get('p95')} / P99={ap.get('p99')} px (points={ap.get('count')})")
    lines.append(f"- PCK@1px = {loc['pck_at_1px']} | PCK@2px = {loc['pck_at_2px']}")
    lines.append("- 四边系统性偏移 bias (px，正=预测边向 GT 外侧偏移): " + ", ".join(
        f"{k}={loc['edge_bias_px'].get(k)}" for k in EDGE_NAMES
    ))
    lines.append("- 分层 MPE (px): 宽桶=" + ", ".join(
        f"{k}:{v}" for k, v in loc["mpe_by_width_bucket"].items()
    ) + " | 倾角=" + ", ".join(f"{k}:{v}" for k, v in loc["mpe_by_aspect"].items())
      + f" | 双板帧={loc['mpe_dual_plate']}")
    lines.append("")
    lines.append("## 2. 关键点排列与绕序错误")
    lines.append("")
    lines.append(f"- 循环置换错误 = {order['permutation_errors']} (rate={order['keypoint_permutation_error_rate']})")
    lines.append(f"- 非顺时针/绕序错误 = {order['winding_errors']} (rate={order['winding_error_rate']})")
    lines.append(f"- 综合 90°/180°/绕序错误率 = **{order['permutation_or_winding_error_rate']}** "
                 f"(目标 0.0%，{'PASS' if order['zero_error_target_passed'] else 'FAIL'})")
    lines.append(f"- 循环置换直方图 (shift 0/1/2/3): {order['cyclic_shift_histogram']}")
    lines.append("")
    lines.append("## 3. 分层召回")
    lines.append("")
    lines.append(f"- 总召回: {rec['overall']['matched']}/{rec['overall']['gt']} = **{rec['overall']['recall']}**")
    lines.append("")
    lines.append("| 表观宽桶 (px) | GT | 召回 | 召回率 | MPE (px) |")
    lines.append("|---|---|---|---|---|")
    for k in WIDTH_BUCKETS:
        v = rec["by_width_bucket"][k]
        lines.append(f"| `{k}` | {v['gt']} | {v['matched']} | {v['recall']} | {v['mpe_px']} |")
    lines.append("")
    lines.append("| 侧视倾角桶 (aspect w/h) | GT | 召回 | 召回率 | MPE (px) |")
    lines.append("|---|---|---|---|---|")
    for k in ASPECT_BUCKETS:
        v = rec["by_aspect"][k]
        lines.append(f"| `{k}` | {v['gt']} | {v['matched']} | {v['recall']} | {v['mpe_px']} |")
    lines.append("")
    dp = rec["dual_plate"]
    lines.append(f"- 双板同框: frames={dp['frames']}, gt_instances={dp['gt_instances']}, "
                 f"matched={dp['matched_instances']}, 全召回帧={dp['all_recalled_frames']}, "
                 f"**同时召回率={dp['simultaneous_recall']}**, 实例召回率={dp['instance_recall']}")
    lines.append("")
    lines.append("## 4. 语义与颜色指标")
    lines.append("")
    lines.append(f"- Digit Macro-F1 (GT readable armor) = **{sem['digit_macro_f1']}** | accuracy = {sem['digit_accuracy']}")
    lines.append(f"- Color Error Rate = **{sem['color_error_rate']}** | accuracy = {sem['color_accuracy']}")
    lines.append(f"- Background 误接受率 = **{sem['background_false_acceptance_rate']}** (n_bg={sem['counts']['background_items']})")
    lines.append(f"- Unknown 误接受率 = **{sem['unknown_false_acceptance_rate']}** (n_unknown_armor={sem['counts']['unknown_armor_items']})")
    lines.append(f"- Unknown/Background 综合误接受率 = **{sem['unknown_or_background_false_acceptance_rate']}**")
    lines.append(f"- Readability 拒识覆盖率 = **{sem['readability_rejection_coverage']}** | 接受样本准确率 = **{sem['readability_accepted_accuracy']}** "
                 f"| 接受覆盖率 = {sem['readability_accept_coverage']}")
    lines.append(f"- 语义样本计数: {sem['counts']}")
    lines.append("")
    lines.append("## 5. 端到端推理延迟基准（当前设备实测，预热排除）")
    lines.append("")
    e2e = lat.get("e2e_ms", {})
    lines.append(f"- 设备/后端: {lat.get('device')} | batch={lat.get('batch_size')} | warmup={lat.get('warmup')} | iters={lat.get('iterations')}")
    lines.append(f"- **E2E p50={e2e.get('p50')} ms, p95={e2e.get('p95')} ms, p99={e2e.get('p99')} ms** "
                 f"(mean={e2e.get('mean')} ms, stage1_included={lat.get('stage1_included')})")
    if lat.get("stage1_ms"):
        s1 = lat["stage1_ms"]
        lines.append(f"- Stage1 (ONNX): p50={s1.get('p50')} / p95={s1.get('p95')} / p99={s1.get('p99')} ms")
    if lat.get("warp_ms"):
        w = lat["warp_ms"]
        lines.append(f"- warpPerspective(K): p50={w.get('p50')} / p95={w.get('p95')} / p99={w.get('p99')} ms")
    if lat.get("stage2_ms"):
        s2 = lat["stage2_ms"]
        lines.append(f"- Stage2 static batch: p50={s2.get('p50')} / p95={s2.get('p95')} / p99={s2.get('p99')} ms")
    if lat.get("note"):
        lines.append(f"- 说明: {lat['note']}")
    if lat.get("error"):
        lines.append(f"- 错误: {lat['error']}")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="E0/E1/E2 统一非-mAP 硬核评测器（原图四点精度 / 绕序 / 分层召回 / 语义 / 延迟）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--gt", type=Path, required=True, help="GT: Stage1 导出目录/instance_meta.json 或通用 frames JSON/JSONL")
    p.add_argument("--pred", type=Path, required=True, help="预测结果 JSON/JSONL（frames 与/或 samples）")
    p.add_argument("--gt-samples", type=Path, default=None, help="可选：Stage2 manifest.jsonl 作为 samples GT")
    p.add_argument("--pred-samples", type=Path, default=None, help="可选：Stage2 ROI 预测 JSON/JSONL")
    p.add_argument("--split", default="all", help="仅评测指定 split（train/val/test/all）")
    p.add_argument("--iou-thresh", type=float, default=0.5)
    p.add_argument("--out-dir", type=Path, default=Path("eval_results"))
    p.add_argument("--name", default="eval")
    p.add_argument("--benchmark-latency", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--latency-iters", type=int, default=30)
    p.add_argument("--latency-warmup", type=int, default=5)
    p.add_argument("--latency-batch-size", type=int, default=8)
    p.add_argument("--stage2-checkpoint", type=Path, default=None)
    p.add_argument("--stage1-onnx", type=Path, default=None)
    p.add_argument("--stage1-imgsz", default="896x672", help="Stage1 ONNX 输入尺寸 WxH（默认 896x672）")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        t0 = time.time()
        gt_frames = load_gt_frames(args.gt, split_filter=args.split)
        pred_frames = load_pred_frames(args.pred)
        gt_samples: List[Dict[str, Any]] = []
        pred_samples: Dict[str, Dict[str, Any]] = {}
        if args.gt_samples:
            gt_samples = load_samples(args.gt_samples, is_pred=False)
        if args.pred_samples:
            for s in load_samples(args.pred_samples, is_pred=True):
                pred_samples[str(s["roi_id"])] = s
        # samples embedded in --pred JSON are also accepted
        try:
            embedded = _read_json_or_jsonl(args.pred)["samples"]
            for s in embedded:
                roi_id = str(s.get("roi_id") or s.get("sample_id") or "")
                if roi_id:
                    norm = _normalize_sample_pred(s)
                    pred_samples[roi_id] = norm
        except Exception:
            pass
        if not gt_frames and not gt_samples:
            raise RuntimeError("GT 为空（既无 frames 也无 samples）")
        metrics = evaluate_predictions(
            gt_frames, pred_frames, gt_samples, pred_samples,
            split_filter=args.split, iou_thresh=args.iou_thresh,
        )
        latency: Dict[str, Any]
        if args.benchmark_latency:
            imgsz_wh = [int(x) for x in str(args.stage1_imgsz).lower().replace("×", "x").split("x")]
            imgsz_hw = (imgsz_wh[1], imgsz_wh[0])
            latency = benchmark_latency(
                iterations=args.latency_iters, warmup=args.latency_warmup,
                batch_size=args.latency_batch_size,
                stage2_checkpoint=str(args.stage2_checkpoint) if args.stage2_checkpoint else None,
                stage1_onnx=str(args.stage1_onnx) if args.stage1_onnx else None,
                stage1_imgsz_hw=imgsz_hw,
            )
        else:
            latency = {"disabled": True, "e2e_ms": {"p50": None, "p95": None, "p99": None}}
        report = {
            "tool_version": TOOL_VERSION,
            "name": args.name,
            "split_filter": args.split,
            "iou_threshold": float(args.iou_thresh),
            "inputs": {
                "gt": str(args.gt),
                "pred": str(args.pred),
                "gt_samples": str(args.gt_samples) if args.gt_samples else None,
                "pred_samples": str(args.pred_samples) if args.pred_samples else None,
            },
            **metrics,
            "latency": latency,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        out_dir = args.out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "eval_report.json"
        md_path = out_dir / "eval_report.md"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(render_report_md(report), encoding="utf-8")
        loc = report["localization"]
        order = report["keypoint_order"]
        e2e = report["latency"].get("e2e_ms", {})
        print(
            f"[eval] {args.name}: MPE={loc['mpe_px']}px P50/90/95/99={loc['ae_percentiles_px'].get('p50')}/"
            f"{loc['ae_percentiles_px'].get('p90')}/{loc['ae_percentiles_px'].get('p95')}/{loc['ae_percentiles_px'].get('p99')} "
            f"PCK@1/2={loc['pck_at_1px']}/{loc['pck_at_2px']} "
            f"perm/wind_error={order['keypoint_permutation_error_rate']}/{order['winding_error_rate']} "
            f"recall={report['stratified_recall']['overall']['recall']} "
            f"dual_sim_recall={report['stratified_recall']['dual_plate']['simultaneous_recall']} "
            f"digit_f1={report['semantic']['digit_macro_f1']} color_err={report['semantic']['color_error_rate']} "
            f"e2e_p50/95/99={e2e.get('p50')}/{e2e.get('p95')}/{e2e.get('p99')}ms",
            flush=True,
        )
        print(f"[eval] 输出 -> {json_path} / {md_path}", flush=True)
        return 0
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


def _normalize_sample_pred(s: Dict[str, Any]) -> Dict[str, Any]:
    norm = _normalize_frame_instance({"quad_px": None, **s}, is_pred=True)
    return {
        "roi_id": str(s.get("roi_id") or s.get("sample_id")),
        "validity": int(norm["validity"]),
        "readability": int(norm["readability"]),
        "identity": norm["identity"],
        "color": norm["color"],
        "display": norm["display"],
        "orientation": norm["orientation"],
    }


if __name__ == "__main__":
    sys.exit(main())
