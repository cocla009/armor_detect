# -*- coding: utf-8 -*-
"""Step 4 smoke tests: Digit-Swap, violent motion blur, dark-arena Copy-Paste, LODO."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from armor_vision.augment import violent_motion_blur as vmb  # noqa: E402
from armor_vision.data.export_datasets import (  # noqa: E402
    quad_apparent_wh,
    validate_quad_canonical,
    warp_quad_to_roi,
)
from armor_vision.labels import IDENTITY_NAMES, parse_stage1_label  # noqa: E402
from armor_vision.synth import dark_arena_compose as dac  # noqa: E402
from armor_vision.synth import dot_matrix_swap as dms  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: load a few real gold plates (lazily, tiny memory footprint)
# ---------------------------------------------------------------------------

_REAL_PLATE_CACHE: Dict[str, Dict[str, Any]] = {}


def _load_real_plates() -> Dict[str, Dict[str, Any]]:
    """Return {'red': {...}, 'blue': {...}} real gold train plates with reasonable aspect."""
    if _REAL_PLATE_CACHE:
        return _REAL_PLATE_CACHE
    manifest = {}
    with open(ROOT / "outputs/keyframes/manifest.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            manifest[str(r["frame_id"])] = r
    split_obj = json.loads((ROOT / "outputs/keyframes/splits/video_holdout.json").read_text(encoding="utf-8"))
    split_map = {fid: s for s, ids in split_obj["splits"].items() for fid in ids}
    for p in sorted((ROOT / "outputs/bootstrap_labels/gold_review/labelme").glob("*.json")):
        if len(_REAL_PLATE_CACHE) >= 2:
            break
        obj = json.loads(p.read_text(encoding="utf-8"))
        fid = str(obj.get("frame_id") or p.stem)
        if split_map.get(fid) != "train":
            continue
        man = manifest.get(fid)
        if not man or not man.get("image_path"):
            continue
        W = int(obj.get("imageWidth") or 3840)
        H = int(obj.get("imageHeight") or 2160)
        for sh in obj.get("shapes", []) or []:
            fl = sh.get("flags") or {}
            if bool(fl.get("unverified_bbox", False)) or str(fl.get("tier", "")).lower() == "ignore":
                continue
            pts = sh.get("points") or []
            if len(pts) != 4:
                continue
            q = np.asarray(pts[:4], dtype=np.float64)
            if validate_quad_canonical(q, W, H, check_bounds=True) is not None:
                continue
            w, h = quad_apparent_wh(q)
            aspect = w / max(h, 1e-6)
            if not (0.65 <= aspect <= 1.55):
                continue
            try:
                color, identity = parse_stage1_label(str(sh.get("label", "")))
            except Exception:
                color = str(obj.get("color") or man.get("color") or "red")
                identity = "d1"
            if color not in ("red", "blue") or color in _REAL_PLATE_CACHE:
                continue
            img = cv2.imread(str(ROOT / "outputs/keyframes" / man["image_path"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            _REAL_PLATE_CACHE[color] = {
                "img": img, "quad": q, "color": color, "identity": identity,
                "frame_id": fid, "w": w, "h": h, "image_path": man["image_path"],
            }
            break
    if len(_REAL_PLATE_CACHE) < 2:
        raise RuntimeError("无法加载红/蓝真实装甲板样本用于 Step 4 测试")
    return _REAL_PLATE_CACHE


def _roi_for(plate: Dict[str, Any], size: int = 48) -> np.ndarray:
    return warp_quad_to_roi(plate["img"], plate["quad"], margin=0.13, out_size=size)


# ---------------------------------------------------------------------------
# 1) Digit-Swap: erase cleanliness + all 9 glyphs + official base/outpost
# ---------------------------------------------------------------------------

OFFICIAL_BASE_ROWS = [
    "....######....",
    "...#.#..#.#...",
    "...#.#..#.#...",
    "..#..#..#..#..",
    "..#..#..#..#..",
    "..#.##..##.#..",
    "..#.#....#.#..",
    "##############",
    "#...#....#...#",
    "#...#....#...#",
    "#..#......#..#",
    "##############",
]
OFFICIAL_OUTPOST_ROWS = [
    "...######...",
    "...#....#...",
    "...#.##.#...",
    "...#....#...",
    "...######...",
    "...#.##.#...",
    "...#.##.#...",
    "...#.##.#...",
    "..#.####.#..",
    ".#..#..#..#.",
    "#..#....#..#",
    "############",
]


def test_digit_swap_erase_cleanliness_and_all_nine_glyphs() -> None:
    # --- all 9 identity glyphs exist, render, and are geometrically valid ---
    assert set(dms.GLYPH_LIBRARY.keys()) == set(IDENTITY_NAMES)
    for ident in IDENTITY_NAMES:
        g = dms.get_glyph(ident)
        assert g.dtype == bool and dms.validate_glyph(g), f"bad glyph for {ident}"
        assert g.any()
    # multiple distinct random unknown patterns (open-set geometric patterns)
    unk_seeds = [dms.random_unknown_glyph(11 + i) for i in range(5)]
    for g in unk_seeds:
        assert dms.validate_glyph(g)
    uniq = {g.tobytes() for g in unk_seeds}
    assert len(uniq) >= 3, "unknown patterns should be diverse random geometries"

    # --- official high-res Appendix 7/8 base/outpost patterns restored dot-for-dot ---
    assert dms.OFFICIAL_GLYPH_ROWS["base"] == OFFICIAL_BASE_ROWS
    assert dms.OFFICIAL_GLYPH_ROWS["outpost"] == OFFICIAL_OUTPOST_ROWS
    base_g = dms.GLYPH_LIBRARY["base"]
    out_g = dms.GLYPH_LIBRARY["outpost"]
    assert base_g.shape == (12, 14) and out_g.shape == (12, 12)
    assert np.array_equal(base_g, dms.rows_to_bitmap(OFFICIAL_BASE_ROWS))
    assert np.array_equal(out_g, dms.rows_to_bitmap(OFFICIAL_OUTPOST_ROWS))
    # single-LED symmetric outlines: horizontal mirror symmetry
    assert np.array_equal(base_g, base_g[:, ::-1])
    assert np.array_equal(out_g, out_g[:, ::-1])
    # explicit single-LED outline features (no solid filled strokes for base/outpost)
    assert base_g.sum() == sum(r.count("#") for r in OFFICIAL_BASE_ROWS)
    assert out_g.sum() == sum(r.count("#") for r in OFFICIAL_OUTPOST_ROWS)

    plates = _load_real_plates()
    for color in ("red", "blue"):
        plate = plates[color]
        roi48 = _roi_for(plate, 48)
        roi96 = _roi_for(plate, 96)

        # --- erase cleanliness (inner panel reconstructed; border untouched; no digit residual) ---
        erased96, mask = dms.erase_digit_roi(roi96, seed=0, return_mask=True)
        inner = mask > 0
        assert inner.any()
        # LED border outside the inner panel is untouched (allow <=1 sRGB rounding from linear round-trip)
        outside_diff = np.abs(erased96[~inner].astype(np.int16) - roi96[~inner].astype(np.int16))
        assert int(outside_diff.max()) <= 1, f"erase touched the LED border: max diff {outside_diff.max()}"
        orig_inner = roi96[inner].max(axis=1).astype(np.float64)
        erased_inner = erased96[inner].max(axis=1).astype(np.float64)
        assert orig_inner.max() >= 230.0, "test source should contain a bright original digit"
        # residual high-light: erased panel max must be far below the original digit core
        assert erased_inner.max() <= 0.72 * 255.0, f"{color}: bright digit residual max={erased_inner.max()}"
        assert erased_inner.mean() <= 0.62 * 255.0
        assert erased_inner.std() <= 16.0, f"{color}: erased panel not smooth (std={erased_inner.std()})"
        # the pixels that were originally bright digit must not stand out from originally dark background
        bright_sel = orig_inner >= np.percentile(orig_inner, 70)
        dark_sel = orig_inner <= np.percentile(orig_inner, 40)
        contrast = abs(float(roi96[inner][bright_sel].mean()) - float(roi96[inner][dark_sel].mean()))
        erased_contrast = abs(float(erased96[inner][bright_sel].mean()) - float(erased96[inner][dark_sel].mean()))
        assert contrast > 20.0  # sanity: original digit existed
        assert erased_contrast < 3.0, f"{color}: residual digit contrast={erased_contrast}"

        # --- render all 9 classes + off/flash on this real plate ---
        for ident in IDENTITY_NAMES:
            out, meta = dms.digit_swap_roi(roi48, ident, color, state="normal", seed=7, return_meta=True)
            assert out.shape == roi48.shape and out.dtype == np.uint8
            assert np.isfinite(out.astype(np.float64)).all() and out.min() >= 0 and out.max() <= 255
            assert meta["identity_name"] == ident
            assert meta["color_name"] == color
            assert meta["display_name"] == "normal" and meta["readability_name"] == "readable"
            assert meta["validity_name"] == "armor"
            expected_glyph = dms.get_glyph(ident, seed=7) if ident == "unknown" else dms.get_glyph(ident)
            assert meta["glyph_lit_dots"] == int(expected_glyph.sum())
            inner_bright = out[dms.inner_panel_mask(48) > 0].max(axis=1)
            assert float(np.percentile(inner_bright, 95)) > 40.0, f"{ident} rendered too dark"
        out_off, meta_off = dms.digit_swap_roi(roi48, "d4", color, state="off", seed=3, return_meta=True)
        assert meta_off["color_name"] == "grey_off" and meta_off["display_name"] == "off"
        assert meta_off["readability_name"] == "unreadable" and meta_off["readability"] == 0
        assert float(out_off[dms.inner_panel_mask(48) > 0].mean()) < float(roi48[dms.inner_panel_mask(48) > 0].mean())
        out_flash, meta_flash = dms.digit_swap_roi(roi48, "base", color, state="hit_flash", seed=5, return_meta=True)
        assert meta_flash["display_name"] == "flash" and meta_flash["color_name"] == color
        assert meta_flash["identity_name"] == "base"
        assert out_flash.astype(np.float64).mean() > out_off.astype(np.float64).mean()
        # full-scene paste-back H^-1 keeps the quad unchanged and produces a valid scene
        scene_out, quad_out, meta_scene = dms.digit_swap_scene(
            plate["img"], plate["quad"], "base", color, state="normal", seed=1
        )
        assert scene_out.shape == plate["img"].shape and scene_out.dtype == np.uint8
        assert np.allclose(quad_out, plate["quad"], atol=1e-6)
        assert meta_scene["composite_pixels"] > 0


# ---------------------------------------------------------------------------
# 2) Violent motion blur: zero-phase/centroid sync, HDR, PWM, readability
# ---------------------------------------------------------------------------

def _bright_dot_image(color_bgr=(0, 0, 255), H=120, W=160, pos=(80, 60), radius=5):
    img = np.full((H, W, 3), 6, dtype=np.uint8)
    cv2.circle(img, pos, radius, color_bgr, -1)
    return img


def _intensity_centroid(img_bgr: np.ndarray, channel: int = 2, x0: int = 0, x1: int | None = None):
    lin = (img_bgr.astype(np.float32) / 255.0) ** 2.2
    w = lin[..., channel].astype(np.float64)
    if x1 is not None:
        w[:, :x0] = 0
        w[:, x1:] = 0
    s = float(w.sum())
    ys, xs = np.mgrid[0:img_bgr.shape[0], 0:img_bgr.shape[1]]
    return float((w * xs).sum() / max(s, 1e-12)), float((w * ys).sum() / max(s, 1e-12))


def test_violent_motion_blur_three_regimes_centroid_hdr_readability() -> None:
    H, W = 120, 160
    kpts = np.array([[70, 50], [90, 50], [90, 70], [70, 70]], dtype=np.float64)

    # ---------- symmetric PSF has exact zero centroid -> keypoints unchanged ----------
    psf_sym = vmb.make_linear_psf(20, 12.0, nonuniform=False)
    cx, cy = vmb.psf_centroid(psf_sym)
    assert abs(cx) < 1e-6 and abs(cy) < 1e-6

    # ---------- Regime A: foreground-only spin blur; background stays sharp ----------
    imgA = _bright_dot_image(pos=(80, 60), radius=5)
    # far background marker outside the foreground mask
    cv2.circle(imgA, (10, 10), 3, (0, 255, 0), -1)
    outA, kpA, metaA = vmb.foreground_spin_blur(imgA, kpts, blur_len=24.0, angle_deg=8.0, seed=1)
    assert outA.shape == imgA.shape and outA.dtype == np.uint8
    assert np.isfinite(outA.astype(np.float64)).all() and outA.min() >= 0 and outA.max() <= 255
    assert metaA["regime"] == "A"
    assert np.allclose(kpA, kpts, atol=1e-6), "symmetric spin PSF must not shift keypoints"
    assert np.allclose(metaA["psf_centroid_px"], [0.0, 0.0], atol=1e-5)
    # background marker patch nearly unchanged (background sharp)
    bg_diff = np.abs(outA[5:16, 5:16].astype(np.int16) - imgA[5:16, 5:16].astype(np.int16)).mean()
    assert bg_diff < 6.0, f"background should stay sharp for Regime A, mean diff={bg_diff}"
    # foreground dot spread horizontally
    fg_before = imgA[50:71, 60:101].astype(np.float64)
    fg_after = outA[50:71, 60:101].astype(np.float64)
    assert fg_after.sum() > fg_before.sum() * 1.1 or fg_after.max() != fg_before.max()
    assert not np.array_equal(outA, imgA)
    # red-line guards for Regime A
    with pytest.raises(ValueError):
        vmb.foreground_spin_blur(imgA, kpts, blur_len=24.0, angle_deg=20.0)
    with pytest.raises(ValueError):
        vmb.foreground_spin_blur(imgA, kpts, blur_len=7.0, angle_deg=0.0)
    with pytest.raises(ValueError):
        vmb.foreground_spin_blur(imgA, kpts, blur_len=37.0, angle_deg=0.0)

    # ---------- Regime B: global linear/curved HDR blur + exact centroid keypoint sync ----------
    imgB = _bright_dot_image(pos=(80, 60), radius=4)
    outB_lin, kpB_lin, metaB_lin = vmb.global_motion_blur(
        imgB, kpts, blur_len=24.0, angle_deg=15.0, curved=False, nonuniform=False, hdr_gain=5.0, seed=2
    )
    assert outB_lin.shape == imgB.shape and outB_lin.dtype == np.uint8
    assert np.isfinite(outB_lin.astype(np.float64)).all() and outB_lin.min() >= 0 and outB_lin.max() <= 255
    assert np.allclose(kpB_lin, kpts, atol=1e-6)
    mx, my = _intensity_centroid(outB_lin, channel=2)
    assert abs(mx - 80.0) < 0.6 and abs(my - 60.0) < 0.6, "symmetric linear PSF should be zero-phase"

    outB_cur, kpB_cur, metaB_cur = vmb.global_motion_blur(
        imgB, kpts, blur_len=28.0, angle_deg=20.0, curved=True, curvature=0.25,
        nonuniform=True, hdr_gain=5.0, seed=3,
    )
    assert np.isfinite(outB_cur.astype(np.float64)).all() and outB_cur.min() >= 0 and outB_cur.max() <= 255
    cx2, cy2 = metaB_cur["psf_centroid_px"]
    shift = kpB_cur - kpts
    assert np.allclose(shift[0], [cx2, cy2], atol=1e-6) and np.allclose(shift, shift[0], atol=1e-9)
    assert np.hypot(cx2, cy2) > 0.5, "curved asymmetric PSF should have a non-zero centroid"
    mx2, my2 = _intensity_centroid(outB_cur, channel=2)
    measured = np.array([mx2 - 80.0, my2 - 60.0])
    assert np.linalg.norm(measured - np.array([cx2, cy2])) < 1.2, (
        f"image blur centroid {measured} disagrees with keypoint shift {[cx2, cy2]}"
    )
    with pytest.raises(ValueError):
        vmb.global_motion_blur(imgB, kpts, blur_len=4.0)
    with pytest.raises(ValueError):
        vmb.global_motion_blur(imgB, kpts, blur_len=43.0)

    # HDR LED bright pixels must stay vivid saturated neon (not grey smears)
    img_hdr = np.full((120, 160, 3), 5, dtype=np.uint8)
    cv2.rectangle(img_hdr, (72, 54), (88, 66), (0, 0, 255), -1)  # bright red LED bar
    out_hdr, _, meta_hdr = vmb.global_motion_blur(
        img_hdr, None, blur_len=30.0, angle_deg=0.0, curved=False, nonuniform=False, hdr_gain=6.0, seed=0
    )
    assert meta_hdr["hdr_gain"] == 6.0
    px = out_hdr.reshape(-1, 3).astype(np.float32)
    maxc = px.max(axis=1)
    bright = px[maxc > 70.0]
    assert bright.shape[0] > 20
    sat = 1.0 - bright.min(axis=1) / np.maximum(bright.max(axis=1), 1.0)
    assert float(sat.mean()) > 0.55, f"HDR trail washed out / grey: sat={sat.mean()}"
    assert float(bright[:, 2].mean()) > float(bright[:, 0].mean()) * 3.0  # red dominance
    with pytest.raises(ValueError):
        vmb.global_motion_blur(img_hdr, None, blur_len=20.0, hdr_gain=1.5)

    # ---------- Regime C: PWM stroboscopic trail (dashed / multi-period light trail) ----------
    imgC = _bright_dot_image(pos=(80, 60), radius=1)
    outC, kpC, metaC = vmb.stroboscopic_motion_blur(
        imgC, kpts, blur_len=34.0, angle_deg=0.0, periods=4, duty=0.42, phase=0.12,
        hdr_gain=4.0, seed=4,
    )
    assert outC.shape == imgC.shape and outC.dtype == np.uint8
    assert np.isfinite(outC.astype(np.float64)).all() and outC.min() >= 0 and outC.max() <= 255
    assert metaC["regime"] == "C" and metaC["periods"] == 4
    shiftC = kpC - kpts
    assert np.allclose(shiftC[0], metaC["psf_centroid_px"], atol=1e-6)
    mxC, _ = _intensity_centroid(outC, channel=2)
    shift_measured_C = mxC - 80.0
    assert abs(shift_measured_C - metaC["psf_centroid_px"][0]) < 1.2
    # 1D brightness profile along the trajectory should show multiple bright/dark periods
    prof = outC[60, :, 2].astype(np.float64)
    prof_norm = prof / max(prof.max(), 1e-9)
    bright_runs = 0
    in_run = False
    for v in prof_norm:
        if v > 0.25 and not in_run:
            bright_runs += 1
            in_run = True
        elif v < 0.12:
            in_run = False
    assert bright_runs >= 2, f"PWM trail lacks dashed multi-period modulation: runs={bright_runs}"
    with pytest.raises(ValueError):
        vmb.stroboscopic_motion_blur(imgC, kpts, blur_len=24.0, periods=1)
    with pytest.raises(ValueError):
        vmb.stroboscopic_motion_blur(imgC, kpts, blur_len=24.0, periods=6)
    with pytest.raises(ValueError):
        vmb.stroboscopic_motion_blur(imgC, kpts, blur_len=24.0, duty=1.5)

    # unified wrapper supports A/B/C
    for r in ("A", "B", "C"):
        out_r, _, meta_r = vmb.apply_violent_blur(imgB, kpts, regime=r, blur_len=12.0, angle_deg=0.0, seed=1)
        assert out_r.shape == imgB.shape and meta_r["regime"] == r

    # ---------- physical Readability auto-degradation ----------
    assert vmb.blur_readability_label(30.0, 60.0) == 0   # 30 > 0.42 * 60 = 25.2
    assert vmb.blur_readability_label(25.0, 60.0) == 1
    assert vmb.blur_readability_label(20.0, 60.0) == 1
    assert vmb.blur_readability_label(14.0, 30.0) == 0   # 14 > 12.6
    assert vmb.blur_readability_label(12.0, 30.0) == 1
    assert vmb.blur_readability_label(60.0, 110.0) == 1  # near-distance large box exempt
    assert vmb.blur_readability_label(42.0, 110.0) == 1
    assert vmb.blur_readability_label(10.0, 0.0) == 0


# ---------------------------------------------------------------------------
# 3) Dark-arena Copy-Paste: interference injection + zero data leakage
# ---------------------------------------------------------------------------

def test_dark_arena_copypaste_and_zero_leakage(tmp_path: Path) -> None:
    plates = _load_real_plates()
    red = plates["red"]
    blue = plates["blue"]

    # --- single 6mm far-range tiny target: exact scale + keypoint transform ---
    comp_small = dac.compose_dark_arena_scene(
        [{
            "source_img": red["img"], "quad_px": red["quad"],
            "identity": red["identity"], "color_name": "red", "target_width": 24.0,
        }],
        scene_size=(640, 480), seed=101,
        inject_strips=True, inject_ghost=False, inject_occlusion=False,
    )
    assert comp_small["image"].shape == (480, 640, 3) and comp_small["image"].dtype == np.uint8
    inst_s = comp_small["instances"][0]
    w_s, h_s = quad_apparent_wh(np.asarray(inst_s["quad_px"]))
    assert 22.5 <= w_s <= 25.5, f"6mm small target width mismatch: {w_s}"
    assert dac.SMALL_TARGET_WIDTH_RANGE[0] <= 24.0 <= dac.SMALL_TARGET_WIDTH_RANGE[1]

    # --- dual-plate close-neighbour + strips + ghost + corner occlusion ---
    comp = dac.compose_dark_arena_scene(
        [
            {"source_img": red["img"], "quad_px": red["quad"], "identity": red["identity"],
             "color_name": "red", "target_width": 64.0, "source_frame_id": red["frame_id"],
             "source_split": "train", "source_instance_id": 0},
            {"source_img": blue["img"], "quad_px": blue["quad"], "identity": blue["identity"],
             "color_name": "blue", "target_width": 72.0, "source_frame_id": blue["frame_id"],
             "source_split": "train", "source_instance_id": 0},
        ],
        scene_size=(640, 480), seed=202, dual_gap_px=18.0,
        inject_strips=True, strip_count=2,
        inject_ghost=True, inject_occlusion=True,
        occlusion_ratio_range=(0.12, 0.22),
    )
    img = comp["image"]
    meta = comp["meta"]
    assert img.shape == (480, 640, 3) and img.dtype == np.uint8
    assert len(comp["instances"]) == 2, "occlusion / ghost must never create extra positive labels"
    qs = sorted((np.asarray(i["quad_px"], dtype=np.float64) for i in comp["instances"]),
                key=lambda q: float(q[:, 0].min()))
    gap = float(qs[1][:, 0].min() - qs[0][:, 0].max())
    assert 10.0 <= gap <= 35.0, f"dual-plate gap outside 10-35 px: {gap}"
    assert meta["dual_plate"] is True
    assert 1 <= len(meta["strips"]) <= 2 and meta["strips"]
    assert meta["ghost"]["applied"] is True
    assert meta["ghost"]["flip"] == "vertical_flipud"
    gr = meta["ghost"]["ghost_rect_xyxy"]
    assert gr[3] > gr[1] and gr[1] >= max(float(q[:, 1].max()) for q in qs) - 1.0
    occ = meta["occlusion"]
    assert occ["applied"] is True
    frac = float(occ["occlusion_fraction"])
    assert 0.10 - 0.02 <= frac <= 0.25 + 0.02, f"occlusion fraction outside 10-25%: {frac}"
    target_idx = int(occ["target_instance_index"])
    poly = np.asarray(occ["polygon"], dtype=np.float32)
    quad_target = np.asarray(comp["instances"][target_idx]["quad_px"], dtype=np.float32)
    measured_frac = dac.occlusion_fraction(poly, quad_target)
    assert abs(measured_frac - frac) < 0.03
    # dark occluder actually darkens pixels inside its polygon
    assert dac.occlusion_fraction(poly, quad_target) >= 0.08
    # all instance quads remain valid canonical clockwise convex quads
    for inst in comp["instances"]:
        assert validate_quad_canonical(np.asarray(inst["quad_px"]), 640, 480, check_bounds=False) is None

    # --- external --bg-dir background support ---
    bg_dir = tmp_path / "bg"
    bg_dir.mkdir()
    for i, col in enumerate([(40, 30, 35), (20, 25, 45)]):
        bg = np.full((480, 640, 3), col, dtype=np.uint8)
        cv2.putText(bg, f"BG{i}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (150, 150, 150), 3)
        cv2.imwrite(str(bg_dir / f"bg_{i}.jpg"), bg)
    comp_ext = dac.compose_dark_arena_scene(
        [{"source_img": red["img"], "quad_px": red["quad"], "identity": red["identity"],
          "color_name": "red", "target_width": 60.0}],
        bg_dir=bg_dir, scene_size=(640, 480), seed=303,
        inject_strips=False, inject_ghost=False, inject_occlusion=False,
    )
    assert comp_ext["meta"]["background_kind"] == "external"
    assert comp_ext["image"].shape == (480, 640, 3)

    # --- zero-leakage end-to-end build (small synthetic sample count) ---
    out_dir = tmp_path / "gen_out"
    qa_dir = tmp_path / "gen_qa"
    cmd = [
        sys.executable, str(ROOT / "tools/build_generalized_dataset.py"),
        "--split", "video_holdout",
        "--out-dir", str(out_dir),
        "--qa-dir", str(qa_dir),
        "--samples-per-split", "1",
        "--stage2-samples-per-split", "2",
        "--seed", "42",
        "--skip-qa",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"build_generalized_dataset failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    summary = json.loads((out_dir / "generalized_summary.json").read_text(encoding="utf-8"))
    assert summary["leakage_assertions"]["passed"] is True
    split_obj = json.loads((ROOT / "outputs/keyframes/splits/video_holdout.json").read_text(encoding="utf-8"))
    split_sets = {s: set(split_obj["splits"][s]) for s in ("train", "val", "test")}
    all_split_ids = split_sets["train"] | split_sets["val"] | split_sets["test"]

    # Stage 2 manifest rows: every synthetic sample's source frame belongs to its own split
    s2_rows = [
        json.loads(l) for l in (out_dir / "stage2_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(s2_rows) > 0
    train_rows = [r for r in s2_rows if r["split"] == "train"]
    assert len(train_rows) > 0
    required = {
        "roi_id", "image_path", "split", "frame_id", "sample_kind", "source",
        "is_perturbed", "perturb_type", "identity", "color", "validity", "readability",
        "display", "orientation", "source_frame_id", "source_split",
    }
    for r in s2_rows:
        assert required.issubset(r.keys())
        assert r["source_split"] == r["split"], f"split mismatch row {r['roi_id']}"
        assert r["source_frame_id"] in split_sets[r["split"]], f"cross-split source: {r['roi_id']}"
        assert r["source_frame_id"] in all_split_ids
        if r["split"] == "train":
            assert r["source_frame_id"] in split_sets["train"]
            assert r["source_frame_id"] not in (split_sets["val"] | split_sets["test"])
        p = out_dir / r["image_path"]
        assert p.is_file()
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        assert im is not None and im.shape == (48, 48, 3)
    # Stage 1 synthetic scene frames: source frames 100% from same split
    ds_dir = out_dir / "stage1_stage1_agnostic_video_holdout"
    cfg = yaml.safe_load((ds_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["kpt_shape"] == [4, 3] and cfg["flip_idx"] == [1, 0, 3, 2]
    assert cfg["nc"] == 3 and [cfg["names"][i] for i in range(3)] == ["red", "blue", "grey_off"]
    meta_s1 = json.loads((ds_dir / "instance_meta.json").read_text(encoding="utf-8"))
    assert meta_s1["frames"]
    for fr in meta_s1["frames"]:
        assert fr["source_split"] == fr["split"]
        for sfid in fr["source_frame_ids"]:
            assert sfid in split_sets[fr["split"]]
            if fr["split"] == "train":
                assert sfid in split_sets["train"]
    for s in ("train", "val", "test"):
        for lf in (ds_dir / "labels" / s).glob("*.txt"):
            txt = lf.read_text(encoding="utf-8").strip()
            assert txt
            assert all(len(line.split()) == 17 for line in txt.splitlines())


# ---------------------------------------------------------------------------
# 4) LODO closed-loop validation (real digit 4 strictly held out)
# ---------------------------------------------------------------------------

def test_lodo_closed_loop_generalization(tmp_path: Path) -> None:
    report_path = tmp_path / "lodo_validation_report.json"
    cmd = [
        sys.executable, str(ROOT / "tools/build_generalized_dataset.py"),
        "--run-lodo-check",
        "--lodo-report", str(report_path),
        "--lodo-epochs", "8",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, f"LODO check failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    assert report_path.is_file()
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["stage"] == "lodo_validation"
    assert rep["meta"]["split"] == "lodo_holdout_digit4"
    assert rep["meta"]["held_out_digit"] == "d4"
    assert rep["meta"]["train_real_digits"] == ["d1", "d3", "d7"]
    assert rep["zero_leakage"]["real_digit4_excluded_from_train_sources"] is True
    assert rep["zero_leakage"]["test_split_is_100pct_real_digit4"] is True
    assert rep["zero_leakage"]["test_source_frames_used_for_training"] is False
    tm = rep["test_metrics"]
    assert tm["n_samples"] >= 100  # full real digit-4 test split (131 valid shapes)
    random_chance = 1.0 / len(IDENTITY_NAMES)
    assert tm["d4_recall"] >= 0.35, f"Digit-Swap synthetic 4 failed to generalize: recall={tm['d4_recall']}"
    assert tm["d4_recall"] >= 2.5 * random_chance, (
        f"d4 recall {tm['d4_recall']} is too close to random guessing {random_chance:.3f}"
    )
    assert rep["generalization_pass"] is True
    assert len(rep["history"]) == 8


def test_generated_qa_grids_and_report_exist() -> None:
    """The actual workspace run must have produced 3 high-res 4x4 QA grids and the LODO report."""
    qa_dir = ROOT / "outputs/generalized_qa"
    names = [
        "qa_digit_swap_grid.jpg",
        "qa_motion_blur_grid.jpg",
        "qa_dark_arena_copypaste_grid.jpg",
    ]
    for name in names:
        p = qa_dir / name
        assert p.is_file() and p.stat().st_size > 50_000, f"missing QA grid: {p}"
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert im is not None
        h, w = im.shape[:2]
        assert w >= 1200 and h >= 1200, f"QA grid too small: {name} {w}x{h}"
    rep_path = ROOT / "outputs/lodo_validation_report.json"
    assert rep_path.is_file()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["generalization_pass"] is True and rep["test_metrics"]["d4_recall"] >= 0.35
    out_dir = ROOT / "outputs/datasets_generalized"
    assert (out_dir / "generalized_summary.json").is_file()
    summary = json.loads((out_dir / "generalized_summary.json").read_text(encoding="utf-8"))
    assert summary["leakage_assertions"]["passed"] is True
    assert summary["stage1_counts_by_split"]["train"]["frames"] > 0
    assert summary["stage2_total"] > 0
