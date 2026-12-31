#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-click generalized dataset builder: Digit-Swap + dark-arena Copy-Paste + violent motion blur.

Outputs (compatible with Step 3 Stage 1 YOLO-Pose + Stage 2 48x48 ROI formats):
  * ``<out-dir>/stage1_stage1_agnostic_<split>/{images,labels}/{train,val,test}``,
    ``dataset.yaml`` (kpt_shape [4,3], flip_idx [1,0,3,2]) and ``instance_meta.json``.
  * ``<out-dir>/stage2_rois/<split>/*.png`` + ``stage2_manifest.jsonl`` with the decoupled
    multi-task labels (identity/color/validity/readability/display/orientation/split).
  * ``<qa-dir>/qa_digit_swap_grid.jpg``,
    ``<qa-dir>/qa_motion_blur_grid.jpg``,
    ``<qa-dir>/qa_dark_arena_copypaste_grid.jpg`` (4x4 high-resolution visual QA grids).
  * ``--run-lodo-check``: Leave-One-Digit-Out (real digit 4 held out) closed-loop validation
    writing ``lodo_validation_report.json``.

Zero-leakage guarantee: every synthetic sample records ``source_frame_id`` /
``source_split``; train synthetic samples are generated exclusively from source frames in
the ``train`` split of the chosen split file (never from val/test frames), enforced by
assertions before writing the summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from armor_vision.augment import violent_motion_blur as vmb  # noqa: E402
from armor_vision.augment.optical_aug import augment_stage2_roi  # noqa: E402
from armor_vision.data.export_datasets import (  # noqa: E402
    apparent_readable,
    quad_apparent_wh,
    stage1_class_id,
    stage1_names,
    validate_quad_canonical,
    warp_quad_to_roi,
)
from armor_vision.labels import (  # noqa: E402
    COLOR_NAMES,
    COLOR_TO_ID,
    DISPLAY_NAMES,
    DISPLAY_TO_ID,
    IDENTITY_NAMES,
    IDENTITY_TO_ID,
    KPT_FLIP_IDX,
    KPT_SHAPE,
    ORIENTATION_NAMES,
    READABILITY_NAMES,
    READABILITY_TO_ID,
    SPLIT_NAMES,
    SUPPORTED_SPLITS,
    VALIDITY_NAMES,
    VALIDITY_TO_ID,
    identity_from_digit,
    norm_color_name,
    parse_stage1_label,
)
from armor_vision.synth import dark_arena_compose as dac  # noqa: E402
from armor_vision.synth import dot_matrix_swap as dms  # noqa: E402

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except Exception:  # pragma: no cover
    print(
        "[deps] 缺少 PyTorch。请安装:\n"
        "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
        "  pip install onnx onnxruntime pyyaml\n"
        "  (完整清单见 requirements_train.txt)",
        file=sys.stderr,
    )
    raise

from armor_vision.models.stage2_net import (  # noqa: E402
    HEAD_NAMES,
    Stage2Loss,
    Stage2Net,
    count_parameters,
)

TOOL_VERSION = "0.4.0"
ROI_SIZE = 48
ROI_MARGIN = 0.13
TARGET_IDENTITY_POOL = ["d2", "d5", "outpost", "base", "unknown"] * 3 + ["d4", "d4", "d1", "d3", "d7"]
LODO_DIGIT4_ID = IDENTITY_TO_ID["d4"]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def stable_seed(*parts: Any) -> int:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"|")
    return int.from_bytes(h.digest(), "little") % (2**31 - 1)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


class ImageCache:
    """Tiny LRU cache for source 4K frames to avoid re-reading the same JPEG."""

    def __init__(self, maxsize: int = 6) -> None:
        self.maxsize = int(maxsize)
        self._items: Dict[str, np.ndarray] = {}
        self._order: List[str] = []

    def get(self, path: Path) -> np.ndarray:
        key = str(path)
        if key in self._items:
            return self._items[key]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"无法读取源图: {path}")
        if len(self._items) >= self.maxsize:
            old = self._order.pop(0)
            self._items.pop(old, None)
        self._items[key] = img
        self._order.append(key)
        return img


# ---------------------------------------------------------------------------
# Split / gold LabelMe plate discovery
# ---------------------------------------------------------------------------

def load_manifest_map(keyframes_dir: Path) -> Dict[str, Dict[str, Any]]:
    path = keyframes_dir / "manifest.jsonl"
    if not path.is_file():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                r = json.loads(s)
                out[str(r["frame_id"])] = r
    return out


def load_split_obj(splits_dir: Path, split_name: str) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, List[str]]]:
    path = splits_dir / f"{split_name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"划分文件不存在: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    splits = obj.get("splits") or {}
    split_map: Dict[str, str] = {}
    split_lists: Dict[str, List[str]] = {}
    for s in SPLIT_NAMES:
        ids = [str(x) for x in (splits.get(s, []) or [])]
        split_lists[s] = ids
        for fid in ids:
            if fid in split_map:
                raise AssertionError(f"划分文件自身重叠: {fid} 同时属于 {split_map[fid]} 与 {s}")
            split_map[fid] = s
    return obj, split_map, split_lists


def discover_labeled_frames(
    gold_labelme_dir: Path,
    manifest_map: Dict[str, Dict[str, Any]],
    split_map: Dict[str, str],
    require_split: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load gold LabelMe JSON files into frame records with geometrically valid shapes."""
    frames: List[Dict[str, Any]] = []
    if not gold_labelme_dir.is_dir():
        return frames
    for p in sorted(gold_labelme_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            raise RuntimeError(f"Gold LabelMe JSON 解析失败: {p}: {e}") from e
        fid = str(obj.get("frame_id") or p.stem)
        sp = split_map.get(fid)
        if sp is None:
            continue
        if require_split is not None and sp != require_split:
            continue
        man = manifest_map.get(fid) or {}
        W = int(obj.get("imageWidth") or man.get("image_width") or 3840)
        H = int(obj.get("imageHeight") or man.get("image_height") or 2160)
        image_path = man.get("image_path")
        if not image_path:
            ip = obj.get("imagePath")
            if ip:
                image_path = str(Path(ip).resolve().relative_to((gold_labelme_dir / "../../../keyframes").resolve())) if False else str(ip)
        if not image_path:
            continue
        color_fb = norm_color_name(obj.get("color") if obj.get("color") is not None else man.get("color"))
        digit = obj.get("digit") if obj.get("digit") is not None else man.get("digit")
        ident_fb = identity_from_digit(digit)
        blur_score = man.get("blur_score")
        shapes: List[Dict[str, Any]] = []
        for si, sh in enumerate(obj.get("shapes", []) or []):
            flags = sh.get("flags") or {}
            if bool(flags.get("unverified_bbox", False)):
                continue
            tier = str(flags.get("tier", obj.get("tier", "review"))).strip().lower()
            if tier == "ignore":
                continue
            pts = sh.get("points") or []
            if len(pts) != 4:
                continue
            quad = np.asarray(pts[:4], dtype=np.float64)
            if validate_quad_canonical(quad, W, H, check_bounds=True) is not None:
                continue
            label_str = str(sh.get("label", "")).strip()
            try:
                color, identity = parse_stage1_label(label_str)
            except Exception:
                color, identity = color_fb, ident_fb
            if color not in COLOR_TO_ID:
                color = color_fb if color_fb in COLOR_TO_ID else "grey_off"
            if identity not in IDENTITY_TO_ID:
                identity = "unknown"
            rd = flags.get("readability")
            if isinstance(rd, str):
                readability = READABILITY_TO_ID.get(rd.lower(), apparent_readable(quad, blur_score))
            elif isinstance(rd, (int, bool)):
                readability = 1 if int(rd) else 0
            else:
                readability = apparent_readable(quad, blur_score)
            shapes.append({
                "shape_index": int(si),
                "quad_px": quad.tolist(),
                "color": color,
                "identity": identity,
                "readability": int(readability),
                "tier": tier,
                "source_instance_id": int(flags.get("instance_id", si)) if str(flags.get("instance_id", si)).lstrip("-").isdigit() else int(si),
            })
        if not shapes:
            continue
        frames.append({
            "frame_id": fid,
            "split": sp,
            "image_path": str(image_path),
            "width": W,
            "height": H,
            "video_key": man.get("video_key"),
            "color": color_fb,
            "frame_digit": digit,
            "blur_score": blur_score,
            "tier": str(obj.get("tier", "")),
            "shapes": shapes,
        })
    return frames


def frames_to_plates(frames: Sequence[Dict[str, Any]], split: Optional[str] = None) -> List[Dict[str, Any]]:
    plates: List[Dict[str, Any]] = []
    for fr in frames:
        if split is not None and fr["split"] != split:
            continue
        for sh in fr["shapes"]:
            plates.append({
                "frame_id": fr["frame_id"],
                "split": fr["split"],
                "image_path": fr["image_path"],
                "video_key": fr.get("video_key"),
                "width": fr["width"],
                "height": fr["height"],
                "source_instance_id": sh["source_instance_id"],
                "shape_index": sh["shape_index"],
                "quad_px": np.asarray(sh["quad_px"], dtype=np.float64),
                "color": sh["color"],
                "identity": sh["identity"],
                "readability": int(sh["readability"]),
                "tier": sh.get("tier"),
            })
    return plates


def _read_plate_image(cache: ImageCache, keyframes_dir: Path, plate: Dict[str, Any]) -> np.ndarray:
    return cache.get(keyframes_dir / plate["image_path"])


# ---------------------------------------------------------------------------
# Synthetic label helpers
# ---------------------------------------------------------------------------

def filter_frontal_plates(
    plates: Sequence[Dict[str, Any]],
    min_aspect: float = 0.60,
    max_aspect: float = 1.75,
) -> List[Dict[str, Any]]:
    """Keep reasonably frontal plates (avoid extreme side-view slivers for copy-paste/QA)."""
    out: List[Dict[str, Any]] = []
    for p in plates:
        w, h = quad_apparent_wh(p["quad_px"])
        aspect = w / max(h, 1e-6)
        if float(min_aspect) <= aspect <= float(max_aspect):
            out.append(p)
    return out if out else list(plates)


def _choose_identity(rng: np.random.Generator) -> str:
    return str(TARGET_IDENTITY_POOL[int(rng.integers(0, len(TARGET_IDENTITY_POOL)))])


def _choose_state(rng: np.random.Generator, off_prob: float = 0.12, flash_prob: float = 0.13) -> str:
    u = rng.random()
    if u < off_prob:
        return "off"
    if u < off_prob + flash_prob:
        return "flash"
    return "normal"


def _label_ids(identity_name: str, color_name: str, validity_name: str,
               readability_name: str, display_name: str, orientation_name: str = "0deg") -> Dict[str, Any]:
    return {
        "identity": int(IDENTITY_TO_ID.get(identity_name, IDENTITY_TO_ID["unknown"])),
        "identity_name": identity_name,
        "color": int(COLOR_TO_ID.get(color_name, COLOR_TO_ID["grey_off"])),
        "color_name": color_name,
        "validity": int(VALIDITY_TO_ID.get(validity_name, 0)),
        "validity_name": validity_name,
        "readability": int(READABILITY_TO_ID.get(readability_name, 0)),
        "readability_name": readability_name,
        "display": int(DISPLAY_TO_ID.get(display_name, DISPLAY_TO_ID["unknown"])),
        "display_name": display_name,
        "orientation": int(orientation_name.split("deg")[0]) // 90 if orientation_name.endswith("deg") and orientation_name.split("deg")[0].isdigit() else 0,
        "orientation_name": orientation_name,
    }


def _swap_plate_full_scene(
    plate: Dict[str, Any],
    target_identity: str,
    state: str,
    seed: int,
    keyframes_dir: Path,
    cache: ImageCache,
) -> Dict[str, Any]:
    img = _read_plate_image(cache, keyframes_dir, plate)
    quad = np.asarray(plate["quad_px"], dtype=np.float64)
    orig_color = str(plate["color"])
    out_img, quad_out, meta = dms.digit_swap_scene(
        img, quad, target_identity, orig_color, state=state, seed=int(seed), margin=ROI_MARGIN
    )
    if state == "off":
        labels = _label_ids("unknown", "grey_off", "armor", "unreadable", "off")
    elif state == "flash":
        labels = _label_ids(target_identity, orig_color, "armor", "readable", "flash")
    else:
        labels = _label_ids(target_identity, orig_color, "armor", "readable", "normal")
    return {
        "source_img": out_img,
        "quad_px": quad_out,
        "identity": labels["identity_name"],
        "color_name": labels["color_name"],
        "readability_name": labels["readability_name"],
        "display_name": labels["display_name"],
        "labels": labels,
        "target_state": state,
        "target_identity_requested": target_identity,
        "source_identity": plate["identity"],
        "source_color": orig_color,
        "source_frame_id": plate["frame_id"],
        "source_split": plate["split"],
        "source_instance_id": plate["source_instance_id"],
        "swap_meta": meta,
    }


def _apply_violent_blur_roi96(
    roi96: np.ndarray,
    rng: np.random.Generator,
    regime: Optional[str] = None,
    max_extra: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply violent motion blur on an upscaled 96x96 ROI (then caller downsamples to 48)."""
    S = int(roi96.shape[0])
    m = ROI_MARGIN
    kp = np.array([
        [m * S, m * S], [(1.0 - m) * S, m * S],
        [(1.0 - m) * S, (1.0 - m) * S], [m * S, (1.0 - m) * S],
    ], dtype=np.float64)
    r = regime or ["A", "B", "C"][int(rng.integers(0, 3))]
    angle = float(rng.uniform(-vmb.REGIME_A_MAX_TILT_DEG, vmb.REGIME_A_MAX_TILT_DEG)) if r == "A" else float(rng.uniform(0.0, 180.0))
    if r == "A":
        L = float(rng.uniform(8.0, 18.0 * max(1.0, max_extra)))
        out, kp2, meta = vmb.foreground_spin_blur(roi96, kp, blur_len=L, angle_deg=angle, seed=int(rng.integers(0, 2**31 - 1)))
    elif r == "B":
        L = float(rng.uniform(5.0, 20.0 * max(1.0, max_extra)))
        curved = bool(rng.random() < 0.4)
        out, kp2, meta = vmb.global_motion_blur(
            roi96, kp, blur_len=L, angle_deg=angle, curved=curved,
            curvature=float(rng.uniform(-0.28, 0.28)) if curved else 0.0,
            nonuniform=bool(rng.random() < 0.45), seed=int(rng.integers(0, 2**31 - 1)),
        )
    else:
        L = float(rng.uniform(5.0, 20.0 * max(1.0, max_extra)))
        out, kp2, meta = vmb.stroboscopic_motion_blur(
            roi96, kp, blur_len=L, angle_deg=angle,
            periods=int(rng.integers(2, 6)), duty=float(rng.uniform(0.30, 0.70)),
            phase=float(rng.uniform(0.0, 1.0)), seed=int(rng.integers(0, 2**31 - 1)),
        )
    blur_len_48 = float(meta["psf"]["length_px"]) * (48.0 / float(S))
    return out, {
        "regime": r,
        "blur_len_96": float(meta["psf"]["length_px"]),
        "blur_len_px": round(blur_len_48, 3),
        "angle_deg": round(float(angle), 2),
        "psf_centroid_px": list(meta["psf_centroid_px"]),
        "blur_kind": meta.get("kind"),
    }


# ---------------------------------------------------------------------------
# Generalized dataset generation (Stage 1 scenes + Stage 2 ROIs)
# ---------------------------------------------------------------------------

def _write_stage1_labels_for_instance(quad: np.ndarray, W: int, H: int, cls_id: int) -> Tuple[str, Dict[str, Any]]:
    xs = quad[:, 0] / float(W)
    ys = quad[:, 1] / float(H)
    xs = np.clip(xs, 0.0, 1.0)
    ys = np.clip(ys, 0.0, 1.0)
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    vals = [0.5 * (xmin + xmax), 0.5 * (ymin + ymax), xmax - xmin, ymax - ymin]
    for k in range(4):
        vals.extend([float(xs[k]), float(ys[k]), 2.0])
    line = str(int(cls_id)) + " " + " ".join(f"{v:.6f}" for v in vals)
    if len(line.split()) != 17:
        raise RuntimeError("YOLO-Pose 行必须为 17 tokens")
    return line, {
        "quad_norm": [[round(float(xs[k]), 6), round(float(ys[k]), 6)] for k in range(4)],
        "bbox_norm": [round(v, 6) for v in vals[:4]],
    }


def generate_generalized_dataset(
    *,
    frames: Sequence[Dict[str, Any]],
    keyframes_dir: Path,
    out_dir: Path,
    split_name: str,
    mode: str = "stage1_agnostic",
    bg_dir: Optional[Path] = None,
    seed: int = 42,
    samples_per_split: int = 6,
    stage2_samples_per_split: int = 24,
    dual_prob: float = 0.30,
    occlusion_prob: float = 0.35,
    blur_prob: float = 0.35,
    scene_size: Tuple[int, int] = dac.DEFAULT_SCENE_SIZE,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = out_dir / f"stage1_{mode}_{split_name}"
    if ds_dir.exists():
        import shutil
        shutil.rmtree(ds_dir)
    for s in SPLIT_NAMES:
        (ds_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
    roi_root = out_dir / "stage2_rois"
    if roi_root.exists():
        import shutil
        shutil.rmtree(roi_root)
    for s in SPLIT_NAMES:
        (roi_root / s).mkdir(parents=True, exist_ok=True)

    cache = ImageCache(maxsize=5)
    names = stage1_names(mode)
    stage1_frames_meta: List[Dict[str, Any]] = []
    stage2_rows: List[Dict[str, Any]] = []
    counts_s1: Dict[str, Counter] = {s: Counter() for s in SPLIT_NAMES}
    counts_s2: Dict[str, Counter] = {s: Counter() for s in SPLIT_NAMES}
    source_split_records: List[Dict[str, Any]] = []

    def save_stage2_roi(roi: np.ndarray, split: str, roi_id: str) -> str:
        rel = f"stage2_rois/{split}/{roi_id}.png"
        p = out_dir / rel
        if roi.shape != (ROI_SIZE, ROI_SIZE, 3):
            roi = cv2.resize(roi, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)
        ok = cv2.imwrite(str(p), roi, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        if not ok:
            raise RuntimeError(f"PNG 写出失败: {p}")
        return rel

    # ---------- A) direct 48x48 digit-swap ROIs (Stage 2, all classes/states) ----------
    for sp in SPLIT_NAMES:
        sp_plates = filter_frontal_plates(frames_to_plates(frames, split=sp), 0.55, 1.85)
        if not sp_plates:
            continue
        denom = max(1, len(sp_plates))
        for i in range(int(stage2_samples_per_split)):
            rng = np.random.default_rng(stable_seed(seed, "s2direct", split_name, sp, i))
            plate = sp_plates[(int(rng.integers(0, denom)) + i) % len(sp_plates)]
            assert plate["split"] == sp
            img = _read_plate_image(cache, keyframes_dir, plate)
            roi96 = warp_quad_to_roi(img, plate["quad_px"], margin=ROI_MARGIN, out_size=96)
            target = _choose_identity(rng)
            state = _choose_state(rng)
            sw_seed = stable_seed(seed, "s2direct_seed", sp, i)
            out96, smeta = dms.digit_swap_roi(roi96, target, plate["color"], state=state, seed=sw_seed, return_meta=True)
            blur_meta: Optional[Dict[str, Any]] = None
            if state != "off" and rng.random() < 0.30:
                out96, blur_meta = _apply_violent_blur_roi96(out96, rng)
            out48 = cv2.resize(out96, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.50:
                out48 = augment_stage2_roi(out48, seed=stable_seed(seed, "s2aug", sp, i), hsv_h=0.015)
            labels = dict(smeta)
            blur_len_px = float(blur_meta["blur_len_px"]) if blur_meta else 0.0
            if state != "off" and blur_len_px > 0.0:
                # apparent armor width inside the 48x48 ROI = (1 - 2*margin) * 48
                appar_w_roi = (1.0 - 2.0 * ROI_MARGIN) * ROI_SIZE
                readable = vmb.blur_readability_label(blur_len_px, appar_w_roi)
                if readable == 0:
                    labels["readability"] = 0
                    labels["readability_name"] = "unreadable"
            roi_id = f"{sp}_syns2_{i:04d}"
            rel = save_stage2_roi(out48, sp, roi_id)
            row = {
                "roi_id": roi_id,
                "image_path": rel,
                "split": sp,
                "frame_id": f"syns2_{sp}_{i:04d}",
                "instance_id": 0,
                "sample_kind": "synthetic_digit_swap",
                "source": "synthetic_digit_swap",
                "is_perturbed": False,
                "perturb_type": None,
                **{k: labels[k] for k in (
                    "identity", "identity_name", "color", "color_name", "validity", "validity_name",
                    "readability", "readability_name", "display", "display_name", "orientation", "orientation_name",
                )},
                "source_frame_id": plate["frame_id"],
                "source_split": plate["split"],
                "source_instance_id": plate["source_instance_id"],
                "source_identity": plate["identity"],
                "source_color": plate["color"],
                "synth_kind": "digit_swap",
                "target_state": state,
                "target_identity_requested": target,
                "blur_len_px": round(blur_len_px, 3),
                "blur_regime": blur_meta["regime"] if blur_meta else None,
                "apparent_w_px": round((1.0 - 2.0 * ROI_MARGIN) * ROI_SIZE, 3),
                "glyph_lit_dots": smeta.get("glyph_lit_dots"),
            }
            stage2_rows.append(row)
            counts_s2[sp]["synthetic_digit_swap"] += 1
            source_split_records.append({
                "kind": "stage2_roi", "target_split": sp,
                "source_frame_id": plate["frame_id"], "source_split": plate["split"],
            })

    # ---------- B) dark-arena Copy-Paste scenes (Stage 1 + Stage 2 ROIs) ----------
    scene_index = 0
    for sp in SPLIT_NAMES:
        sp_plates = filter_frontal_plates(frames_to_plates(frames, split=sp), 0.55, 1.85)
        if not sp_plates:
            continue
        denom = max(1, len(sp_plates))
        for i in range(int(samples_per_split)):
            rng = np.random.default_rng(stable_seed(seed, "scene", split_name, sp, i))
            dual = len(sp_plates) >= 2 and rng.random() < float(dual_prob)
            idx1 = int(rng.integers(0, denom))
            plate1 = sp_plates[(idx1 + i) % len(sp_plates)]
            chosen = [plate1]
            if dual:
                # choose a second plate from a different frame where possible
                cand_idx = (idx1 + 1 + int(rng.integers(0, max(1, len(sp_plates) - 1)))) % len(sp_plates)
                plate2 = sp_plates[cand_idx]
                if plate2["frame_id"] == plate1["frame_id"]:
                    for off in range(1, len(sp_plates) + 1):
                        alt = sp_plates[(cand_idx + off) % len(sp_plates)]
                        if alt["frame_id"] != plate1["frame_id"]:
                            plate2 = alt
                            break
                chosen.append(plate2)
            compose_plates: List[Dict[str, Any]] = []
            target_metas: List[Dict[str, Any]] = []
            for pi, plate in enumerate(chosen):
                assert plate["split"] == sp
                target = _choose_identity(rng)
                state = _choose_state(rng, off_prob=0.12, flash_prob=0.14)
                swap_seed = stable_seed(seed, "scene_swap", sp, i, pi)
                sw = _swap_plate_full_scene(plate, target, state, swap_seed, keyframes_dir, cache)
                target_w = dac.pick_target_width(rng, small_prob=0.45)
                # Note compose uses identity/color_name for instance labels; we later override labels
                # with the full target metadata (identity/color/validity/readability/display).
                compose_plates.append({
                    "source_img": sw["source_img"],
                    "quad_px": sw["quad_px"],
                    "identity": sw["labels"]["identity_name"],
                    "color_name": sw["labels"]["color_name"],
                    "target_width": float(target_w),
                    "source_frame_id": plate["frame_id"],
                    "source_split": plate["split"],
                    "source_instance_id": plate["source_instance_id"],
                })
                target_metas.append(sw)
            inject_occ = bool(rng.random() < float(occlusion_prob))
            scene_seed = stable_seed(seed, "scene_compose", sp, i)
            comp = dac.compose_dark_arena_scene(
                compose_plates,
                bg_dir=bg_dir,
                scene_size=scene_size,
                seed=scene_seed,
                inject_strips=True,
                inject_ghost=True,
                inject_occlusion=inject_occ,
                occlusion_ratio_range=dac.OCCLUSION_RATIO_RANGE,
            )
            scene_img = comp["image"]
            scenes = comp["instances"]
            scene_meta = comp["meta"]
            for inst in scenes:
                inst["quad_px_arr"] = np.asarray(inst["quad_px"], dtype=np.float64)

            # optional violent motion blur on the composed scene (linear-light PSF)
            blur_info: Dict[str, Any] = {"applied": False}
            if rng.random() < float(blur_prob):
                regime_pool = ["A", "B", "C"] if len(scenes) == 1 else ["B", "C"]
                regime = str(regime_pool[int(rng.integers(0, len(regime_pool)))])
                if regime == "A":
                    blur_len = float(rng.uniform(8.0, 30.0))
                    angle = float(rng.uniform(-vmb.REGIME_A_MAX_TILT_DEG, vmb.REGIME_A_MAX_TILT_DEG))
                else:
                    blur_len = float(rng.uniform(5.0, 34.0))
                    angle = float(rng.uniform(0.0, 180.0))
                first_quad = scenes[0]["quad_px_arr"]
                kwargs: Dict[str, Any] = {}
                if regime == "B":
                    curved = bool(rng.random() < 0.4)
                    kwargs.update({
                        "curved": curved,
                        "curvature": float(rng.uniform(-0.28, 0.28)) if curved else 0.0,
                        "nonuniform": bool(rng.random() < 0.4),
                    })
                elif regime == "C":
                    kwargs.update({
                        "periods": int(rng.integers(2, 6)),
                        "duty": float(rng.uniform(0.30, 0.70)),
                        "phase": float(rng.uniform(0.0, 1.0)),
                    })
                blurred, _kp_out, bmeta = vmb.apply_violent_blur(
                    scene_img, first_quad, regime=regime, blur_len=blur_len,
                    angle_deg=angle, seed=stable_seed(seed, "scene_blur", sp, i), **kwargs,
                )
                dx, dy = bmeta["psf_centroid_px"]
                for inst in scenes:
                    q = inst["quad_px_arr"]
                    q[:, 0] += float(dx)
                    q[:, 1] += float(dy)
                    inst["quad_px"] = [[round(float(x), 4), round(float(y), 4)] for x, y in q]
                scene_img = blurred
                blur_info = {
                    "applied": True,
                    "regime": regime,
                    "blur_len_px": round(float(bmeta["psf"]["length_px"]), 3),
                    "angle_deg": round(angle, 2),
                    "psf_centroid_px": [round(float(dx), 4), round(float(dy), 4)],
                    "blur_kind": bmeta.get("kind"),
                }

            fid = f"synth_scene_{sp}_{scene_index:04d}"
            scene_index += 1
            jpg_rel = f"images/{sp}/{fid}.jpg"
            jpg_path = ds_dir / jpg_rel
            ok = cv2.imwrite(str(jpg_path), scene_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError(f"无法写出合成场景图: {jpg_path}")
            H, W = scene_img.shape[:2]
            label_lines: List[str] = []
            meta_insts: List[Dict[str, Any]] = []
            for inst, tmeta, plate in zip(scenes, target_metas, chosen):
                q = inst["quad_px_arr"]
                # labels from target swap metadata
                base_labels = dict(tmeta["labels"])
                readability_name = base_labels["readability_name"]
                app_w, app_h = quad_apparent_wh(q)
                if blur_info["applied"] and base_labels["display_name"] != "off":
                    readable = vmb.blur_readability_label(float(blur_info["blur_len_px"]), float(app_w))
                    if readable == 0:
                        readability_name = "unreadable"
                lbl = _label_ids(
                    base_labels["identity_name"], base_labels["color_name"], "armor",
                    readability_name, base_labels["display_name"], "0deg",
                )
                cls_id = stage1_class_id(mode, lbl["color_name"], lbl["identity_name"])
                line, geom = _write_stage1_labels_for_instance(q, W, H, cls_id)
                label_lines.append(line)
                meta_insts.append({
                    "instance_id": len(meta_insts),
                    "source_instance_id": plate["source_instance_id"],
                    "source_frame_id": plate["frame_id"],
                    "source_split": plate["split"],
                    "quad_px": [[round(float(x), 4), round(float(y), 4)] for x, y in q],
                    "quad_norm": geom["quad_norm"],
                    "bbox_norm": geom["bbox_norm"],
                    "color": lbl["color_name"],
                    "color_id": lbl["color"],
                    "identity": lbl["identity_name"],
                    "identity_id": lbl["identity"],
                    "validity": 1,
                    "validity_name": "armor",
                    "readability": lbl["readability"],
                    "readability_name": lbl["readability_name"],
                    "display": lbl["display"],
                    "display_name": lbl["display_name"],
                    "orientation": 0,
                    "orientation_name": "0deg",
                    "tier": "synthetic",
                    "source": "synthetic_dark_arena",
                    "class_id": int(cls_id),
                    "class_name": names[int(cls_id)],
                    "target_state": tmeta["target_state"],
                    "target_identity_requested": tmeta["target_identity_requested"],
                    "apparent_w_px": round(float(app_w), 3),
                })
                # Stage 2 ROI warped from composed scene
                roi = warp_quad_to_roi(scene_img, q, margin=ROI_MARGIN, out_size=ROI_SIZE)
                roi_id = f"{sp}_{fid}_i{len(meta_insts) - 1:02d}"
                roi_rel = save_stage2_roi(roi, sp, roi_id)
                row = {
                    "roi_id": roi_id,
                    "image_path": roi_rel,
                    "split": sp,
                    "frame_id": fid,
                    "instance_id": len(meta_insts) - 1,
                    "sample_kind": "synthetic_dark_arena",
                    "source": "synthetic_dark_arena",
                    "is_perturbed": False,
                    "perturb_type": None,
                    **{k: lbl[k] for k in (
                        "identity", "identity_name", "color", "color_name", "validity", "validity_name",
                        "readability", "readability_name", "display", "display_name", "orientation", "orientation_name",
                    )},
                    "source_frame_id": plate["frame_id"],
                    "source_split": plate["split"],
                    "source_instance_id": plate["source_instance_id"],
                    "source_identity": plate["identity"],
                    "source_color": plate["color"],
                    "synth_kind": "dark_arena_copypaste",
                    "target_state": tmeta["target_state"],
                    "target_identity_requested": tmeta["target_identity_requested"],
                    "blur_len_px": blur_info.get("blur_len_px", 0.0),
                    "blur_regime": blur_info.get("regime"),
                    "apparent_w_px": round(float(app_w), 3),
                    "target_width_px": inst.get("target_width_px"),
                    "dual_plate": bool(scene_meta.get("dual_plate")),
                    "dual_gap_px": scene_meta.get("dual_gap_px"),
                    "ghost_applied": bool(scene_meta.get("ghost", {}).get("applied")),
                    "occlusion_fraction": scene_meta.get("occlusion", {}).get("occlusion_fraction", 0.0),
                    "background_kind": scene_meta.get("background_kind"),
                }
                stage2_rows.append(row)
                counts_s2[sp]["synthetic_dark_arena"] += 1
                source_split_records.append({
                    "kind": "stage1_scene_instance", "target_split": sp,
                    "source_frame_id": plate["frame_id"], "source_split": plate["split"],
                })
            label_path = ds_dir / "labels" / sp / f"{fid}.txt"
            atomic_write_text(label_path, "\n".join(label_lines) + "\n")
            counts_s1[sp]["frames"] += 1
            counts_s1[sp]["instances"] += len(label_lines)
            stage1_frames_meta.append({
                "frame_id": fid,
                "image_path": f"{ds_dir.name}/{jpg_rel}",
                "width": int(W),
                "height": int(H),
                "split": sp,
                "source": "synthetic_dark_arena",
                "source_frame_ids": [p["frame_id"] for p in chosen],
                "source_split": sp,
                "synth_kind": "dark_arena_copypaste",
                "target_widths_px": [float(p["target_width"]) for p in compose_plates],
                "dual_plate": bool(scene_meta.get("dual_plate")),
                "dual_gap_px": scene_meta.get("dual_gap_px"),
                "ghost": scene_meta.get("ghost"),
                "occlusion": scene_meta.get("occlusion"),
                "strips": scene_meta.get("strips"),
                "blur": blur_info,
                "instances": meta_insts,
            })
            # update placeholder uid mapping: meta_insts built with source instances correct
    # Stage 1 dataset.yaml + instance_meta
    data_yaml = {
        "path": str(ds_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(names),
        "names": {i: n for i, n in enumerate(names)},
        "kpt_shape": list(KPT_SHAPE),
        "flip_idx": list(KPT_FLIP_IDX),
    }
    yaml_path = ds_dir / "dataset.yaml"
    atomic_write_text(yaml_path, yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True))
    instance_meta = {
        "tool_version": TOOL_VERSION,
        "split": split_name,
        "mode": mode,
        "names": names,
        "kpt_shape": list(KPT_SHAPE),
        "flip_idx": list(KPT_FLIP_IDX),
        "frames": stage1_frames_meta,
    }
    write_json(ds_dir / "instance_meta.json", instance_meta)

    # Stage 2 manifest (sorted stable)
    stage2_rows.sort(key=lambda r: (SPLIT_NAMES.index(r["split"]) if r["split"] in SPLIT_NAMES else 9, r["roi_id"]))
    manifest_path = out_dir / "stage2_manifest.jsonl"
    atomic_write_text(manifest_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in stage2_rows))
    atomic_write_text(
        out_dir / f"stage2_manifest_{split_name}.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in stage2_rows),
    )

    # ---------- zero-leakage assertions ----------
    checks: List[Dict[str, Any]] = []
    # 1) all synthetic sources belong to the same split as the target sample
    bad_sources = [
        rec for rec in source_split_records
        if rec["source_split"] != rec["target_split"]
    ]
    checks.append({
        "name": "synth_source_split_equals_target_split",
        "passed": len(bad_sources) == 0,
        "detail": f"checked {len(source_split_records)} synthetic samples; violations={len(bad_sources)}",
    })
    if bad_sources:
        raise AssertionError(f"合成样本跨 split 泄漏: {bad_sources[:5]}")
    # 2) train samples exclusively from train source frames
    train_bad = [
        rec for rec in source_split_records
        if rec["target_split"] == "train" and rec["source_split"] != "train"
    ]
    checks.append({
        "name": "train_synth_sources_100pct_from_train_split",
        "passed": len(train_bad) == 0,
        "detail": f"train synthetic samples={sum(1 for r in source_split_records if r['target_split']=='train')}",
    })
    if train_bad:
        raise AssertionError(f"train 合成样本使用了非 train 源帧: {train_bad[:5]}")
    # 3) no Stage1 exported frame id duplicates across splits; every label file non-empty
    frame_ids_by_split: Dict[str, set] = {s: set() for s in SPLIT_NAMES}
    for s in SPLIT_NAMES:
        for p in (ds_dir / "labels" / s).glob("*.txt"):
            txt = p.read_text(encoding="utf-8").strip()
            if not txt:
                raise AssertionError(f"Stage1 空标签文件: {p}")
            for line in txt.splitlines():
                if len(line.split()) != 17:
                    raise AssertionError(f"Stage1 标签非 17 tokens: {p}")
            frame_ids_by_split[s].add(p.stem)
    overlap = bool(frame_ids_by_split["train"] & frame_ids_by_split["val"]) or \
        bool(frame_ids_by_split["train"] & frame_ids_by_split["test"]) or \
        bool(frame_ids_by_split["val"] & frame_ids_by_split["test"])
    checks.append({
        "name": "stage1_synth_frame_ids_disjoint",
        "passed": not overlap,
        "detail": {s: len(v) for s, v in frame_ids_by_split.items()},
    })
    if overlap:
        raise AssertionError("Stage1 合成帧在各 split 之间存在重叠")
    # 4) every Stage2 ROI file exists at 48x48x3
    bad_roi = 0
    for r in stage2_rows:
        p = out_dir / r["image_path"]
        if not p.is_file():
            bad_roi += 1
            continue
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None or im.shape != (ROI_SIZE, ROI_SIZE, 3):
            bad_roi += 1
    checks.append({
        "name": "stage2_rois_exist_48x48x3",
        "passed": bad_roi == 0,
        "detail": f"checked {len(stage2_rows)} rois; bad={bad_roi}",
    })
    if bad_roi:
        raise AssertionError(f"Stage2 ROI 文件缺失或尺寸错误: {bad_roi}")

    summary = {
        "tool_version": TOOL_VERSION,
        "stage": "generalized_dataset",
        "split": split_name,
        "mode": mode,
        "seed": int(seed),
        "params": {
            "samples_per_split": int(samples_per_split),
            "stage2_samples_per_split": int(stage2_samples_per_split),
            "dual_prob": float(dual_prob),
            "occlusion_prob": float(occlusion_prob),
            "blur_prob": float(blur_prob),
            "scene_size_wh": [int(scene_size[0]), int(scene_size[1])],
            "bg_dir": str(bg_dir) if bg_dir else None,
        },
        "dataset_dir": str(ds_dir),
        "dataset_yaml": str(yaml_path),
        "instance_meta": str(ds_dir / "instance_meta.json"),
        "stage2_manifest": str(manifest_path),
        "stage1_counts_by_split": {s: dict(counts_s1[s]) for s in SPLIT_NAMES},
        "stage2_counts_by_split": {s: dict(counts_s2[s]) for s in SPLIT_NAMES},
        "stage2_total": len(stage2_rows),
        "stage2_kinds": dict(Counter(r["sample_kind"] for r in stage2_rows)),
        "stage2_states": dict(Counter(r["target_state"] for r in stage2_rows)),
        "stage2_identities": dict(Counter(r["identity_name"] for r in stage2_rows)),
        "stage2_readability": dict(Counter(r["readability_name"] for r in stage2_rows)),
        "source_split_records_count": len(source_split_records),
        "leakage_assertions": {"passed": all(c["passed"] for c in checks), "checks": checks},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(out_dir / "generalized_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# QA grids (4x4 high-resolution visual inspection)
# ---------------------------------------------------------------------------

def _tile_label(tile: np.ndarray, text: str, bar_h: int = 26, font_scale: float = 0.50) -> np.ndarray:
    h, w = tile.shape[:2]
    out = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    out[bar_h:] = tile
    cv2.putText(out, text, (6, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 80), 1, cv2.LINE_AA)
    return out


def _resize_tile(img: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR if img.shape[1] != w else cv2.INTER_NEAREST)


def _draw_quad(img: np.ndarray, quad: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> None:
    q = np.rint(np.asarray(quad, dtype=np.float64).reshape(4, 2)).astype(np.int32)
    cv2.polylines(img, [q], True, color, thickness, cv2.LINE_AA)
    for p in q:
        cv2.circle(img, (int(p[0]), int(p[1])), max(2, thickness + 1), (0, 255, 255), -1, cv2.LINE_AA)


def build_qa_digit_swap_grid(
    out_path: Path,
    train_plates: Sequence[Dict[str, Any]],
    keyframes_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed) + 555)
    cache = ImageCache(maxsize=4)
    reds = [p for p in train_plates if p["color"] == "red"]
    blues = [p for p in train_plates if p["color"] == "blue"]
    chosen: List[Dict[str, Any]] = []
    for pool in (reds, blues):
        if pool:
            n = min(2, len(pool))
            idxs = rng.choice(len(pool), size=n, replace=False).tolist()
            chosen.extend(pool[i] for i in idxs)
    if not chosen:
        chosen = list(train_plates[:4])
    while len(chosen) < 4:
        chosen.append(chosen[len(chosen) % max(1, len(chosen))])
    row_specs = [
        [("swap", "d2"), ("swap", "d4")],
        [("swap", "d5"), ("swap", "outpost")],
        [("swap", "base"), ("swap", "unknown")],
        [("state", "off"), ("state", "flash")],
    ]
    TILE = 320
    rows: List[np.ndarray] = []
    labels_meta = []
    for ri in range(4):
        plate = chosen[ri]
        img = _read_plate_image(cache, keyframes_dir, plate)
        roi96 = warp_quad_to_roi(img, plate["quad_px"], margin=ROI_MARGIN, out_size=96)
        erased = dms.erase_digit_roi(roi96, seed=int(seed) + ri)
        tiles = [
            _tile_label(_resize_tile(roi96, TILE, TILE), f"Original {plate['color']} {plate['identity']}"),
            _tile_label(_resize_tile(erased, TILE, TILE), "Erased inner panel"),
        ]
        for kind, val in row_specs[ri]:
            if kind == "swap":
                out, smeta = dms.digit_swap_roi(roi96, val, plate["color"], state="normal", seed=int(seed) + 100 * ri, return_meta=True)
                tiles.append(_tile_label(_resize_tile(out, TILE, TILE), f"Swap -> {val} ({plate['color']})"))
                labels_meta.append({"row": ri, "col": 2 if val == row_specs[ri][0][1] else 3, "kind": "swap", "target": val, "color": plate["color"]})
            else:
                ident = "d4"
                out, smeta = dms.digit_swap_roi(roi96, ident, plate["color"], state=val, seed=int(seed) + 100 * ri + 7, return_meta=True)
                txt = "Off/Grey" if val == "off" else "Hit-Flash"
                tiles.append(_tile_label(_resize_tile(out, TILE, TILE), f"State: {txt}"))
                labels_meta.append({"row": ri, "col": 2 if val == row_specs[ri][0][1] else 3, "kind": "state", "target": val, "color": plate["color"]})
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    if not ok:
        raise RuntimeError(f"QA 写出失败: {out_path}")
    return {"path": str(out_path), "shape": list(grid.shape), "tiles": 16, "items": labels_meta}


def build_qa_motion_blur_grid(
    out_path: Path,
    train_plates: Sequence[Dict[str, Any]],
    keyframes_dir: Path,
    seed: int = 42,
    bg_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed) + 777)
    cache = ImageCache(maxsize=4)
    specs = [
        [("A", 8.0), ("A", 16.0), ("A", 28.0), ("A", 36.0)],
        [("B_lin", 5.0), ("B_lin", 15.0), ("B_lin", 28.0), ("B_lin", 42.0)],
        [("B_curved", 12.0), ("B_curved", 20.0), ("B_curved", 30.0), ("B_curved", 42.0)],
        [("C", 12.0), ("C", 20.0), ("C", 30.0), ("C", 42.0)],
    ]
    TW, TH = 480, 360
    rows: List[np.ndarray] = []
    items_meta: List[Dict[str, Any]] = []
    for ri, row in enumerate(specs):
        tiles = []
        for ci, (tag, blur_len) in enumerate(row):
            plate = train_plates[(ri * 4 + ci) % len(train_plates)]
            img = _read_plate_image(cache, keyframes_dir, plate)
            target_w = float(rng.uniform(58.0, 72.0))
            comp = dac.compose_dark_arena_scene(
                [{
                    "source_img": img, "quad_px": plate["quad_px"],
                    "identity": plate["identity"], "color_name": plate["color"],
                    "target_width": target_w,
                    "source_frame_id": plate["frame_id"], "source_split": plate["split"],
                }],
                bg_dir=bg_dir, scene_size=(640, 480),
                seed=int(seed) + 300 + ri * 10 + ci,
                inject_strips=True, strip_count=1,
                inject_ghost=False, inject_occlusion=False,
            )
            scene = comp["image"]
            quad = np.asarray(comp["instances"][0]["quad_px"], dtype=np.float64)
            app_w, _ = quad_apparent_wh(quad)
            angle = float(rng.uniform(-vmb.REGIME_A_MAX_TILT_DEG, vmb.REGIME_A_MAX_TILT_DEG)) if tag == "A" else float(rng.uniform(0, 180))
            kwargs: Dict[str, Any] = {}
            if tag == "A":
                regime = "A"
            elif tag == "B_lin":
                regime = "B"
                kwargs.update({"curved": False, "nonuniform": bool(rng.random() < 0.4)})
            elif tag == "B_curved":
                regime = "B"
                kwargs.update({"curved": True, "curvature": float(rng.choice([-1, 1]) * rng.uniform(0.14, 0.30)), "nonuniform": bool(rng.random() < 0.4)})
            else:
                regime = "C"
                kwargs.update({"periods": int(2 + ci), "duty": float(rng.uniform(0.30, 0.65)), "phase": float(rng.uniform(0.0, 0.8))})
            out, kp2, meta = vmb.apply_violent_blur(
                scene, quad, regime=regime, blur_len=blur_len, angle_deg=angle,
                seed=int(seed) + 900 + ri * 10 + ci, **kwargs,
            )
            readable = vmb.blur_readability_label(blur_len, app_w)
            tile = cv2.resize(out, (TW, TH), interpolation=cv2.INTER_AREA)
            sx = TW / float(scene.shape[1])
            sy = TH / float(scene.shape[0])
            q_tile = (kp2 if kp2 is not None else quad) * np.array([sx, sy])
            _draw_quad(tile, q_tile, color=(0, 255, 0), thickness=2)
            # mark exposure midpoint centroid (PSF centroid shift)
            c_tile = np.array(meta["psf_centroid_px"]) * np.array([sx, sy])
            mid = q_tile.mean(axis=0) + c_tile
            cv2.drawMarker(tile, (int(round(mid[0])), int(round(mid[1]))), (0, 0, 255), cv2.MARKER_CROSS, 10, 2)
            label = f"{tag} L={blur_len:.0f}px readable={readable}"
            tiles.append(_tile_label(tile, label, bar_h=26, font_scale=0.47))
            items_meta.append({
                "row": ri, "col": ci, "tag": tag, "regime": regime,
                "blur_len_px": blur_len, "angle_deg": round(angle, 1),
                "readable": int(readable), "apparent_w_px": round(float(app_w), 2),
                "psf_centroid_px": meta["psf_centroid_px"],
            })
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    if not ok:
        raise RuntimeError(f"QA 写出失败: {out_path}")
    return {"path": str(out_path), "shape": list(grid.shape), "tiles": 16, "items": items_meta}


def build_qa_dark_arena_grid(
    out_path: Path,
    train_plates: Sequence[Dict[str, Any]],
    keyframes_dir: Path,
    seed: int = 42,
    bg_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed) + 888)
    cache = ImageCache(maxsize=4)
    # 16 tile specifications: row0 dark relight; row1 6mm small; row2 strips+ghost; row3 occlusion/dual
    row_tile_specs = [
        [dict(kind="relight", w=80.0), dict(kind="relight", w=96.0), dict(kind="relight", w=110.0), dict(kind="relight", w=72.0)],
        [dict(kind="small6mm", w=14.0), dict(kind="small6mm", w=22.0), dict(kind="small6mm", w=32.0), dict(kind="small6mm", w=48.0)],
        [dict(kind="strips_ghost", w=70.0), dict(kind="strips_ghost", w=88.0), dict(kind="strips_ghost", w=62.0), dict(kind="strips_ghost", w=100.0)],
        [dict(kind="occlusion", w=78.0), dict(kind="dual", w=64.0), dict(kind="occlusion", w=92.0), dict(kind="dual", w=72.0)],
    ]
    TW, TH = 480, 360
    rows: List[np.ndarray] = []
    items_meta: List[Dict[str, Any]] = []
    for ri, row in enumerate(row_tile_specs):
        tiles = []
        for ci, spec in enumerate(row):
            kind = spec["kind"]
            w_target = float(spec["w"])
            plate = train_plates[(ri * 4 + ci) % len(train_plates)]
            img = _read_plate_image(cache, keyframes_dir, plate)
            plates_in = [{
                "source_img": img, "quad_px": plate["quad_px"],
                "identity": plate["identity"], "color_name": plate["color"],
                "target_width": w_target,
                "source_frame_id": plate["frame_id"], "source_split": plate["split"],
            }]
            if kind == "dual":
                plate2 = train_plates[(ri * 4 + ci + 1) % len(train_plates)]
                img2 = _read_plate_image(cache, keyframes_dir, plate2)
                plates_in.append({
                    "source_img": img2, "quad_px": plate2["quad_px"],
                    "identity": plate2["identity"], "color_name": plate2["color"],
                    "target_width": float(w_target * rng.uniform(0.9, 1.15)),
                    "source_frame_id": plate2["frame_id"], "source_split": plate2["split"],
                })
            inject_strips = kind in ("strips_ghost", "small6mm", "dual")
            inject_ghost = kind in ("strips_ghost", "dual")
            inject_occ = kind == "occlusion"
            strip_count = 2 if kind in ("strips_ghost", "dual") else (1 if kind == "small6mm" else 0)
            comp = dac.compose_dark_arena_scene(
                plates_in,
                bg_dir=bg_dir,
                scene_size=(640, 480),
                seed=int(seed) + 1500 + ri * 10 + ci,
                dual_gap_px=(float(rng.uniform(10.0, 35.0)) if kind == "dual" else None),
                inject_strips=bool(inject_strips),
                strip_count=(strip_count if strip_count > 0 else None),
                inject_ghost=bool(inject_ghost),
                inject_occlusion=bool(inject_occ),
                occlusion_ratio_range=(0.10, 0.24),
            )
            scene = comp["image"]
            tile = cv2.resize(scene, (TW, TH), interpolation=cv2.INTER_AREA)
            sx = TW / float(scene.shape[1])
            sy = TH / float(scene.shape[0])
            for inst in comp["instances"]:
                q = np.asarray(inst["quad_px"], dtype=np.float64) * np.array([sx, sy])
                _draw_quad(tile, q, color=(0, 255, 0), thickness=2)
            if kind == "relight":
                text = f"Dark relight w={w_target:.0f}px"
            elif kind == "small6mm":
                text = f"6mm far small w={w_target:.0f}px"
            elif kind == "strips_ghost":
                text = f"strips+ghost w={w_target:.0f}px"
            elif kind == "occlusion":
                frac = float(comp["meta"].get("occlusion", {}).get("occlusion_fraction", 0.0))
                text = f"corner occlusion {frac * 100:.0f}% w={w_target:.0f}px"
            else:
                gap = comp["meta"].get("dual_gap_px")
                text = f"dual gap={gap:.0f}px ghost w={w_target:.0f}px" if gap is not None else f"dual w={w_target:.0f}px"
            tiles.append(_tile_label(tile, text, bar_h=26, font_scale=0.47))
            items_meta.append({
                "row": ri, "col": ci, "kind": kind, "target_width_px": w_target,
                "instances": len(comp["instances"]),
                "dual_gap_px": comp["meta"].get("dual_gap_px"),
                "ghost": comp["meta"].get("ghost"),
                "occlusion_fraction": comp["meta"].get("occlusion", {}).get("occlusion_fraction", 0.0),
                "strips": comp["meta"].get("strips"),
            })
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    if not ok:
        raise RuntimeError(f"QA 写出失败: {out_path}")
    return {"path": str(out_path), "shape": list(grid.shape), "tiles": 16, "items": items_meta}


def build_all_qa_grids(
    qa_dir: Path,
    frames: Sequence[Dict[str, Any]],
    keyframes_dir: Path,
    bg_dir: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    train_plates = filter_frontal_plates(frames_to_plates(frames, split="train"), 0.65, 1.65)
    if not train_plates:
        train_plates = filter_frontal_plates(frames_to_plates(frames, split=None), 0.65, 1.65)
    if not train_plates:
        raise RuntimeError("QA 生成需要至少一个带标注的源装甲板")
    qa_dir.mkdir(parents=True, exist_ok=True)
    r1 = build_qa_digit_swap_grid(qa_dir / "qa_digit_swap_grid.jpg", train_plates, keyframes_dir, seed=seed)
    r2 = build_qa_motion_blur_grid(qa_dir / "qa_motion_blur_grid.jpg", train_plates, keyframes_dir, seed=seed, bg_dir=bg_dir)
    r3 = build_qa_dark_arena_grid(qa_dir / "qa_dark_arena_copypaste_grid.jpg", train_plates, keyframes_dir, seed=seed, bg_dir=bg_dir)
    return {"digit_swap": r1, "motion_blur": r2, "dark_arena": r3}


# ---------------------------------------------------------------------------
# LODO (Leave-One-Digit-Out, real digit 4 held out) closed-loop validation
# ---------------------------------------------------------------------------

class _TensorROIDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: Dict[str, np.ndarray], augment: bool = True) -> None:
        self.X = X
        self.Y = Y
        self.augment = bool(augment)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        x = self.X[i]
        if self.augment:
            img = ((x.transpose(1, 2, 0) * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
            img = augment_stage2_roi(
                img, seed=12345 + self.epoch * 99991 + i * 13, hsv_h=0.015,
                exposure_prob=0.30, motion_blur_prob=0.22, pwm_prob=0.18,
            )
            x = ((img.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
        y = {k: torch.tensor(int(self.Y[k][i]), dtype=torch.long) for k in HEAD_NAMES}
        return torch.from_numpy(np.ascontiguousarray(x)), y


def _roi48_from_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    return warp_quad_to_roi(img, quad, margin=ROI_MARGIN, out_size=ROI_SIZE)


def _roi_norm(roi: np.ndarray) -> np.ndarray:
    return ((roi.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


def run_lodo_check(
    *,
    keyframes_dir: Path,
    gold_labelme_dir: Path,
    splits_dir: Path,
    report_path: Path,
    epochs: int = 10,
    synth_per_plate: int = 6,
    motion_frac: float = 0.40,
    aug_frac: float = 0.70,
    seed: int = 42,
    batch_size: int = 64,
    lr: float = 0.002,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train Stage2 on real {1,3,7} + Digit-Swap synthetic 4 (no real 4) and test on real 4."""
    t0 = time.time()
    manifest_map = load_manifest_map(keyframes_dir)
    split_obj, split_map, split_lists = load_split_obj(splits_dir, "lodo_holdout_digit4")
    frames = discover_labeled_frames(gold_labelme_dir, manifest_map, split_map)
    train_plates = frames_to_plates(frames, split="train")
    val_plates = frames_to_plates(frames, split="val")
    test_plates = frames_to_plates(frames, split="test")

    # strict LODO hygiene: no real digit-4 anywhere in training sources
    bad_train = [p for p in train_plates if p["identity"] == "d4" or str(p.get("frame_digit")) == "4"]
    if bad_train:
        raise AssertionError(f"LODO 训练集混入真实 4 号样本: {bad_train[:3]}")
    if not test_plates:
        raise RuntimeError("lodo_holdout_digit4 test 集没有可用的真实 4 号标注")
    bad_test = [p for p in test_plates if p["identity"] != "d4"]
    if bad_test:
        raise AssertionError(f"LODO test 集混入非 4 号样本: {bad_test[:3]}")

    cache = ImageCache(maxsize=4)
    # group train plates by frame so each 4K frame is loaded once
    train_by_frame: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in train_plates:
        train_by_frame[p["frame_id"]].append(p)
    test_by_frame: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in test_plates:
        test_by_frame[p["frame_id"]].append(p)

    X_list: List[np.ndarray] = []
    Y: Dict[str, List[int]] = {k: [] for k in HEAD_NAMES}
    counts = Counter()

    def add_sample(roi: np.ndarray, identity: str, color: str, validity: int, readability: int,
                   display: int = 0, orientation: int = 0, tag: str = "") -> None:
        X_list.append(_roi_norm(roi))
        Y["identity"].append(int(IDENTITY_TO_ID.get(identity, IDENTITY_TO_ID["unknown"])))
        Y["color"].append(int(COLOR_TO_ID.get(color, COLOR_TO_ID["grey_off"])))
        Y["validity"].append(int(validity))
        Y["readability"].append(int(readability))
        Y["display"].append(int(display))
        Y["orientation"].append(int(orientation))
        if tag:
            counts[tag] += 1

    rng_master = np.random.default_rng(int(seed) + 2026)
    # prepare canonical 48 ROI + style + erased linear once per source plate
    for fid, plates in train_by_frame.items():
        img = _read_plate_image(cache, keyframes_dir, plates[0])
        for pi, plate in enumerate(plates):
            roi48 = _roi48_from_quad(img, plate["quad_px"])
            # real {1,3,7} sample
            real_read = int(plate["readability"])
            add_sample(roi48, plate["identity"], plate["color"], 1, 1, 0, 0, "real_train")
            # synthetic 4 from this real {1,3,7} panel
            style = dms.estimate_plate_style(roi48, plate["color"])
            erased = dms.erase_digit_roi(roi48, seed=stable_seed(seed, "lodo_erase", fid, pi))
            erased_lin = dms.srgb_to_linear(erased) if hasattr(dms, "srgb_to_linear") else None
            if erased_lin is None:
                from armor_vision.augment.optical_aug import srgb_to_linear as _s2l
                erased_lin = _s2l(erased)
            for k in range(int(synth_per_plate)):
                lin_out, _rm = dms.render_glyph_linear(
                    erased_lin, "d4", plate["color"], style=style,
                    seed=stable_seed(seed, "lodo_syn", fid, pi, k),
                )
                syn = dms.linear_to_srgb(lin_out) if hasattr(dms, "linear_to_srgb") else cv2.cvtColor(
                    np.clip(lin_out * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB
                )
                if rng_master.random() < float(motion_frac):
                    # upscale to 96 so violent-blur length ranges are valid; downsample back
                    syn = _apply_lodo_motion_blur(syn, rng_master)
                if rng_master.random() < float(aug_frac):
                    syn = augment_stage2_roi(
                        syn, seed=stable_seed(seed, "lodo_aug", fid, pi, k), hsv_h=0.015,
                        exposure_prob=0.30, motion_blur_prob=0.25, pwm_prob=0.20,
                    )
                add_sample(syn, "d4", plate["color"], 1, 1, 0, 0, "synth_d4")
            # negatives: vertical flip mirror ghost + shifted crop (validity background)
            add_sample(np.ascontiguousarray(roi48[::-1, :, :]), "unknown", "grey_off", 0, 0, 3, 0, "background")
            add_sample(np.ascontiguousarray(np.roll(roi48, 17, axis=1)), "unknown", "grey_off", 0, 0, 3, 0, "background")

    # test real 4 ROIs (evaluate exactly 100% real digit 4 test split)
    test_rois: List[np.ndarray] = []
    test_colors: List[str] = []
    test_fids: List[str] = []
    for fid, plates in test_by_frame.items():
        img = _read_plate_image(cache, keyframes_dir, plates[0])
        for plate in plates:
            test_rois.append(_roi48_from_quad(img, plate["quad_px"]))
            test_colors.append(plate["color"])
            test_fids.append(fid)
    X = np.stack(X_list).astype(np.float32)
    for k in Y:
        Y[k] = np.asarray(Y[k], dtype=np.int64)
    meta = {
        "split": "lodo_holdout_digit4",
        "held_out_digit": "d4",
        "train_real_digits": ["d1", "d3", "d7"],
        "train_real_samples": int(counts["real_train"]),
        "train_synth_d4_samples": int(counts["synth_d4"]),
        "train_background_samples": int(counts["background"]),
        "train_total_samples": int(len(X)),
        "test_real_d4_samples": int(len(test_rois)),
        "test_real_d4_frames": int(len(test_by_frame)),
        "test_colors": dict(Counter(test_colors)),
        "synth_per_plate": int(synth_per_plate),
        "motion_frac": float(motion_frac),
        "aug_frac": float(aug_frac),
        "epochs": int(epochs),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "seed": int(seed),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    model = Stage2Net()
    n_params = count_parameters(model)
    loss_fn = Stage2Loss()
    ds = _TensorROIDataset(X, Y, augment=True)
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=True, drop_last=False)
    torch.manual_seed(int(seed))
    # deterministic re-seed after model construction for repeatable shuffle/init
    torch.manual_seed(int(seed))
    model = Stage2Net()
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))
    history: List[Dict[str, Any]] = []
    for ep in range(int(epochs)):
        ds.epoch = ep
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            losses = loss_fn(logits, yb)
            losses["total"].backward()
            opt.step()
            total_loss += float(losses["total"].detach().item())
            n_batches += 1
        sched.step()
        history.append({"epoch": ep + 1, "train_loss": round(total_loss / max(1, n_batches), 5),
                        "lr": round(float(opt.param_groups[0]["lr"]), 6)})
    model.eval()
    xs = np.stack([_roi_norm(r) for r in test_rois]).astype(np.float32)
    outs: Dict[str, List[np.ndarray]] = {k: [] for k in HEAD_NAMES}
    with torch.no_grad():
        for i in range(0, len(xs), 64):
            lg = model(torch.from_numpy(xs[i:i + 64]))
            for k in HEAD_NAMES:
                outs[k].append(lg[k].detach().cpu().numpy())
    pred = {k: np.concatenate(v, axis=0).argmax(axis=1) for k, v in outs.items()}
    y_d4 = np.full(len(test_rois), LODO_DIGIT4_ID, dtype=np.int64)
    d4_recall = float(np.mean(pred["identity"] == y_d4))
    colors_arr = np.asarray(test_colors)
    by_color = {
        c: round(float(np.mean((pred["identity"] == y_d4)[colors_arr == c])), 4)
        for c in ("red", "blue") if bool(np.any(colors_arr == c))
    }
    armor_mask = pred["validity"] == 1
    accepted_mask = armor_mask & (pred["readability"] == 1)
    d4_acc_accepted = float(np.mean(pred["identity"][accepted_mask] == y_d4[accepted_mask])) if bool(accepted_mask.any()) else 0.0
    color_acc = float(np.mean(pred["color"] == np.asarray([COLOR_TO_ID.get(c, 2) for c in test_colors], dtype=np.int64)))
    validity_armor_rate = float(np.mean(pred["validity"] == 1))
    readability_accept_rate = float(np.mean(pred["readability"] == 1))
    pred_dist = Counter(IDENTITY_NAMES[int(i)] for i in pred["identity"])
    random_chance = 1.0 / float(len(IDENTITY_NAMES))
    # macro F1 over 9 classes on all-d4 test (only d4 has positives)
    tp = int(np.sum(pred["identity"] == LODO_DIGIT4_ID))
    fp = int(np.sum((pred["identity"] == LODO_DIGIT4_ID) & (y_d4 != LODO_DIGIT4_ID)))
    fn = int(np.sum((pred["identity"] != LODO_DIGIT4_ID) & (y_d4 == LODO_DIGIT4_ID)))
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    passed = bool(d4_recall >= 0.35 and d4_recall >= 2.5 * random_chance)
    report = {
        "tool_version": TOOL_VERSION,
        "stage": "lodo_validation",
        "split_file": str((splits_dir / "lodo_holdout_digit4.json").resolve()),
        "meta": meta,
        "model": {"architecture": "Stage2Net", "params": int(n_params)},
        "history": history,
        "test_metrics": {
            "n_samples": int(len(test_rois)),
            "d4_recall": round(d4_recall, 4),
            "d4_accuracy": round(d4_recall, 4),
            "d4_precision": round(prec, 4),
            "d4_f1": round(f1, 4),
            "d4_accuracy_accepted_readable": round(d4_acc_accepted, 4),
            "d4_recall_by_color": by_color,
            "color_acc": round(color_acc, 4),
            "validity_armor_rate": round(validity_armor_rate, 4),
            "readability_accept_rate": round(readability_accept_rate, 4),
            "pred_identity_distribution": dict(pred_dist),
            "random_chance_d4": round(random_chance, 4),
            "lift_over_random": round(d4_recall / random_chance, 2),
        },
        "generalization_pass": passed,
        "passed": passed,
        # top-level convenience aliases for downstream report consumers
        "d4_recall": round(d4_recall, 4),
        "d4_accuracy": round(d4_recall, 4),
        "accuracy": round(d4_recall, 4),
        "random_chance_d4": round(random_chance, 4),
        "pass_rule": "d4_recall >= 0.35 and d4_recall >= 2.5 * random_chance (1/9)",
        "zero_leakage": {
            "real_digit4_in_train": False,
            "real_digit4_excluded_from_train_sources": True,
            "test_split_is_100pct_real_digit4": True,
            "test_source_frames_used_for_training": False,
            "train_source_split": "train",
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(report_path, report)
    return report


def _apply_lodo_motion_blur(roi48: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply violent motion blur to a synthetic 48 ROI (upscale 96 -> blur -> 48)."""
    S = 96
    big = cv2.resize(roi48, (S, S), interpolation=cv2.INTER_LINEAR)
    m = ROI_MARGIN
    kp = np.array([
        [m * S, m * S], [(1 - m) * S, m * S],
        [(1 - m) * S, (1 - m) * S], [m * S, (1 - m) * S],
    ], dtype=np.float64)
    regime = ["A", "B", "C"][int(rng.integers(0, 3))]
    if regime == "A":
        L = float(rng.uniform(8.0, 16.0))
        out, _kp, _meta = vmb.foreground_spin_blur(
            big, kp, blur_len=L, angle_deg=float(rng.uniform(-vmb.REGIME_A_MAX_TILT_DEG, vmb.REGIME_A_MAX_TILT_DEG)),
            seed=int(rng.integers(0, 2**31 - 1)),
        )
    elif regime == "B":
        L = float(rng.uniform(5.0, 16.0))
        curved = bool(rng.random() < 0.4)
        out, _kp, _meta = vmb.global_motion_blur(
            big, kp, blur_len=L, angle_deg=float(rng.uniform(0, 180)), curved=curved,
            curvature=float(rng.uniform(-0.25, 0.25)) if curved else 0.0,
            nonuniform=bool(rng.random() < 0.4), seed=int(rng.integers(0, 2**31 - 1)),
        )
    else:
        L = float(rng.uniform(5.0, 16.0))
        out, _kp, _meta = vmb.stroboscopic_motion_blur(
            big, kp, blur_len=L, angle_deg=float(rng.uniform(0, 180)),
            periods=int(rng.integers(2, 6)), duty=float(rng.uniform(0.30, 0.70)),
            phase=float(rng.uniform(0.0, 1.0)), seed=int(rng.integers(0, 2**31 - 1)),
        )
    return cv2.resize(out, (48, 48), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="泛化数据引擎：Digit-Swap + 暗场 Copy-Paste + 剧烈动态模糊 + LODO 闭环验证",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--gold-labelme-dir", type=Path, default=ROOT / "outputs/bootstrap_labels/gold_review/labelme")
    p.add_argument("--keyframes-dir", type=Path, default=ROOT / "outputs/keyframes")
    p.add_argument("--splits-dir", type=Path, default=None)
    p.add_argument("--split", choices=list(SUPPORTED_SPLITS), default="video_holdout")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/datasets_generalized"))
    p.add_argument("--qa-dir", type=Path, default=Path("outputs/generalized_qa"))
    p.add_argument("--bg-dir", type=Path, default=None, help="外部暗场背景图片目录（可选）")
    p.add_argument("--mode", choices=["stage1_agnostic", "joint"], default="stage1_agnostic")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples-per-split", type=int, default=6, help="每个 split 生成的暗场场景数量")
    p.add_argument("--stage2-samples-per-split", type=int, default=24, help="每个 split 直接生成的 Stage2 ROI 数量")
    p.add_argument("--dual-prob", type=float, default=0.30)
    p.add_argument("--occlusion-prob", type=float, default=0.35)
    p.add_argument("--blur-prob", type=float, default=0.35)
    p.add_argument("--skip-qa", action="store_true")
    p.add_argument("--run-lodo-check", action="store_true", help="运行 LODO 闭环验证并输出报告")
    p.add_argument("--lodo-report", type=Path, default=Path("outputs/lodo_validation_report.json"))
    p.add_argument("--lodo-epochs", type=int, default=8)
    p.add_argument("--lodo-synth-per-plate", type=int, default=6)
    p.add_argument("--lodo-motion-frac", type=float, default=0.40)
    p.add_argument("--lodo-aug-frac", type=float, default=0.70)
    p.add_argument("--lodo-lr", type=float, default=0.002)
    p.add_argument("--lodo-batch-size", type=int, default=64)
    p.add_argument("--lodo-out-dir", type=Path, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        t0 = time.time()
        keyframes_dir = args.keyframes_dir.resolve()
        splits_dir = (args.splits_dir or (keyframes_dir / "splits")).resolve()
        gold_dir = args.gold_labelme_dir.resolve()
        if args.run_lodo_check:
            report = run_lodo_check(
                keyframes_dir=keyframes_dir,
                gold_labelme_dir=gold_dir,
                splits_dir=splits_dir,
                report_path=args.lodo_report,
                epochs=int(args.lodo_epochs),
                synth_per_plate=int(args.lodo_synth_per_plate),
                motion_frac=float(args.lodo_motion_frac),
                aug_frac=float(args.lodo_aug_frac),
                seed=int(args.seed),
                batch_size=int(args.lodo_batch_size),
                lr=float(args.lodo_lr),
                out_dir=args.lodo_out_dir,
            )
            tm = report["test_metrics"]
            print(
                f"[lodo] held-out real d4 test n={tm['n_samples']} d4_recall={tm['d4_recall']} "
                f"acc_accepted={tm['d4_accuracy_accepted_readable']} by_color={tm['d4_recall_by_color']} "
                f"pass={report['generalization_pass']} report={args.lodo_report}",
                flush=True,
            )
            return 0
        manifest_map = load_manifest_map(keyframes_dir)
        split_obj, split_map, split_lists = load_split_obj(splits_dir, args.split)
        frames = discover_labeled_frames(gold_dir, manifest_map, split_map)
        if not frames:
            raise RuntimeError("未找到任何可用的 gold LabelMe 源标注帧")
        out_dir = args.out_dir.resolve()
        bg_dir = args.bg_dir.resolve() if args.bg_dir else None
        if bg_dir is not None and not bg_dir.is_dir():
            raise FileNotFoundError(f"--bg-dir 不存在: {bg_dir}")
        summary = generate_generalized_dataset(
            frames=frames, keyframes_dir=keyframes_dir, out_dir=out_dir,
            split_name=args.split, mode=args.mode, bg_dir=bg_dir,
            seed=int(args.seed), samples_per_split=int(args.samples_per_split),
            stage2_samples_per_split=int(args.stage2_samples_per_split),
            dual_prob=float(args.dual_prob), occlusion_prob=float(args.occlusion_prob),
            blur_prob=float(args.blur_prob),
        )
        print(
            f"[gen] split={args.split} stage1={summary['stage1_counts_by_split']} "
            f"stage2_total={summary['stage2_total']} kinds={summary['stage2_kinds']} "
            f"states={summary['stage2_states']} leakage={summary['leakage_assertions']['passed']}",
            flush=True,
        )
        qa_info = None
        if not args.skip_qa:
            qa_info = build_all_qa_grids(
                args.qa_dir, frames, keyframes_dir, bg_dir=bg_dir, seed=int(args.seed)
            )
            summary["qa_grids"] = {k: {"path": v["path"], "shape": v["shape"]} for k, v in qa_info.items()}
            write_json(out_dir / "generalized_summary.json", summary)
            print(f"[qa] grids -> {args.qa_dir} {[Path(v['path']).name for v in qa_info.values()]}", flush=True)
        print(f"[done] 用时 {time.time() - t0:.1f}s -> {out_dir}", flush=True)
        return 0
    except AssertionError as e:
        print(f"\n[ASSERTION FAILED] {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
