# -*- coding: utf-8 -*-
"""Dark-arena Copy-Paste composition and adversarial interference injection.

Capabilities:
  * Procedural dark-arena backgrounds (dark floor/wall, high-contrast overhead
    spotlights, red/blue arena pulse light strips, geometric barrier textures) or an
    external ``--bg-dir`` image directory.
  * Cut out a real armor plate + local chassis (soft feathered mask + linear-light
    additive halo); non-emissive environment pixels are dark-exposed while self-emitting
    LED pixels keep their brightness.
  * Paste at arbitrary target scale, including 6mm far-range 14-48 px tiny targets, with
    exact four-point coordinate transforms.
  * Optional dual-plate close-neighbour composition (10-35 px gap) to avoid NMS conflict
    under fast spin.
  * Adversarial interference injection: unrelated red/blue arena light bars, vertical
    upside-down floor-mirror ghost of the armor (never labelled positive), and dark
    single-corner / edge polygon occlusion covering 10%-25% of the armor quad.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from armor_vision.augment.optical_aug import linear_to_srgb, srgb_to_linear
from armor_vision.data.export_datasets import expand_quad, quad_apparent_wh, validate_quad_canonical
from armor_vision.labels import COLOR_NAMES, IDENTITY_NAMES

SMALL_TARGET_WIDTH_RANGE: Tuple[float, float] = (14.0, 48.0)   # 6mm far-range target
NORMAL_TARGET_WIDTH_RANGE: Tuple[float, float] = (48.0, 120.0)
DUAL_PLATE_GAP_RANGE: Tuple[float, float] = (10.0, 35.0)
OCCLUSION_RATIO_RANGE: Tuple[float, float] = (0.10, 0.25)
DEFAULT_SCENE_SIZE: Tuple[int, int] = (1280, 960)  # (W, H)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - float(edge0)) / max(1e-6, float(edge1) - float(edge0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Emissive LED detection and environment dark-exposure
# ---------------------------------------------------------------------------

def led_emissive_mask_linear(lin: np.ndarray, color_name: Optional[str] = None) -> np.ndarray:
    """Soft LED-emission mask (float 0..1) in linear-light BGR.

    If ``color_name`` is red/blue, uses the corresponding channel dominance (red LED:
    R >> G/B; blue LED: B >> G/R). Otherwise detects any bright saturated emitter.
    """
    lin = np.asarray(lin, dtype=np.float32)
    b, g, r = lin[..., 0], lin[..., 1], lin[..., 2]
    maxc = lin.max(axis=2)
    minc = lin.min(axis=2)
    chroma = maxc - minc
    if color_name == "red":
        dom = r
        excess = r - 0.5 * (g + b)
    elif color_name == "blue":
        dom = b
        excess = b - 0.5 * (g + r)
    else:
        dom = maxc
        excess = chroma
    led = _smoothstep(0.04, 0.30, excess) * _smoothstep(0.06, 0.32, dom)
    # near-white overexposed LED cores still have warm/cool dominance
    core = _smoothstep(0.55, 0.95, maxc) * _smoothstep(0.02, 0.12, excess)
    return np.clip(np.maximum(led, core), 0.0, 1.0).astype(np.float32)


def darken_environment_linear(
    lin: np.ndarray,
    color_name: Optional[str] = None,
    non_emissive_scale: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dark-expose non-emissive environment pixels while preserving LED emission."""
    scale = float(np.clip(non_emissive_scale, 0.05, 1.0))
    led = led_emissive_mask_linear(lin, color_name)
    # keep a soft halo neighbourhood around emitters partially un-attenuated
    sigma = max(1.0, 0.03 * max(lin.shape[0], lin.shape[1]))
    glow = cv2.GaussianBlur(led, (0, 0), sigmaX=sigma, sigmaY=sigma)
    weight = np.clip(np.maximum(led, 0.65 * glow), 0.0, 1.0)
    factor = scale + (1.0 - scale) * weight
    out = np.clip(lin * factor[..., None], 0.0, 1.0)
    return out.astype(np.float32), led


# ---------------------------------------------------------------------------
# Procedural dark arena background + external background loading
# ---------------------------------------------------------------------------

def add_light_strips_linear(
    lin: np.ndarray,
    rng: np.random.Generator,
    n_strips: int = 2,
    strength: float = 1.0,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Add unrelated red/blue long arena field light bars (linear additive glow)."""
    H, W = lin.shape[:2]
    layer = np.zeros((H, W, 3), dtype=np.float32)
    meta: List[Dict[str, Any]] = []
    colors = {
        "red": np.array([0.03, 0.10, 1.0], dtype=np.float32),
        "blue": np.array([1.0, 0.18, 0.03], dtype=np.float32),
    }
    for _ in range(int(n_strips)):
        cname = "red" if rng.random() < 0.5 else "blue"
        color = colors[cname]
        thickness = max(3, int(round(rng.uniform(0.005, 0.014) * H)))
        length = int(rng.uniform(0.18, 0.55) * W)
        cx = int(rng.integers(int(0.1 * W), max(int(0.1 * W) + 1, int(0.9 * W))))
        cy = int(rng.integers(int(0.12 * H), max(int(0.12 * H) + 1, int(0.9 * H))))
        angle = float(rng.uniform(-14.0, 14.0))
        rect = cv2.boxPoints(((float(cx), float(cy)), (float(length), float(thickness)), angle))
        mask = np.zeros((H, W), dtype=np.float32)
        cv2.fillPoly(mask, [np.rint(rect).astype(np.int32)], 1.0)
        if mask.sum() < 1.0:
            continue
        sig_core = max(0.8, thickness * 0.35)
        sig_halo = max(2.0, thickness * 1.6)
        core = cv2.GaussianBlur(mask, (0, 0), sigmaX=sig_core, sigmaY=sig_core)
        halo = cv2.GaussianBlur(mask, (0, 0), sigmaX=sig_halo, sigmaY=sig_halo)
        inten = float(strength) * float(rng.uniform(0.65, 1.15))
        layer += (core[..., None] * 1.35 + halo[..., None] * 0.55) * color[None, None, :] * inten
        meta.append({
            "color": cname,
            "center": [int(cx), int(cy)],
            "length": int(length),
            "thickness": int(thickness),
            "angle_deg": round(angle, 2),
        })
    out = np.clip(lin + layer, 0.0, None).astype(np.float32)
    return out, meta


def generate_dark_arena_background(
    width: int = DEFAULT_SCENE_SIZE[0],
    height: int = DEFAULT_SCENE_SIZE[1],
    seed: int = 0,
    with_strips: bool = True,
) -> np.ndarray:
    """Procedurally generate a dark arena background (uint8 BGR)."""
    W, H = int(width), int(height)
    rng = np.random.default_rng(int(seed) + 4242)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = xx / max(1.0, W - 1.0)
    yn = yy / max(1.0, H - 1.0)
    horizon = int(H * rng.uniform(0.36, 0.52))

    # dark wall / floor base colors (linear light, BGR)
    wall_col = np.array([0.016, 0.014, 0.013], dtype=np.float32) * rng.uniform(0.7, 1.25)
    floor_col = np.array([0.020, 0.018, 0.017], dtype=np.float32) * rng.uniform(0.7, 1.35)
    lin = np.zeros((H, W, 3), dtype=np.float32)
    wall_mask = yy < horizon
    floor_mask = ~wall_mask
    wall_grad = (0.55 + 0.45 * (1.0 - yn / max(1e-6, horizon / H)))
    lin[wall_mask] = wall_col[None, :] * wall_grad[wall_mask, None]
    # floor perspective darkening toward horizon
    floor_t = np.clip((yn - horizon / H) / max(1e-6, 1.0 - horizon / H), 0.0, 1.0)
    floor_grad = 0.55 + 0.7 * floor_t
    lin[floor_mask] = floor_col[None, :] * floor_grad[floor_mask, None]

    # geometric barrier / wall panel textures
    n_panels = int(rng.integers(2, 6))
    for _ in range(n_panels):
        pw = int(rng.uniform(0.12, 0.38) * W)
        ph = int(rng.uniform(0.12, 0.42) * horizon)
        px = int(rng.integers(0, max(1, W - pw)))
        py = int(rng.integers(0, max(1, max(1, horizon - ph))))
        panel_col = wall_col * float(rng.uniform(0.55, 1.4)) * (1.0 if rng.random() < 0.5 else 0.7)
        cv2.rectangle(lin, (px, py), (px + pw, py + ph), panel_col.tolist(), thickness=-1)
        edge = np.clip(panel_col * 2.2 + 0.006, 0, 1).tolist()
        cv2.rectangle(lin, (px, py), (px + pw, py + ph), edge, thickness=1)
        if rng.random() < 0.5:
            cv2.line(lin, (px + pw // 2, py), (px + pw // 2, py + ph), (panel_col * 0.7).tolist(), 1)

    # floor perspective tile lines converging to a vanishing point on the horizon
    vp_x = float(W * rng.uniform(0.35, 0.65))
    vp_y = float(horizon)
    for k in range(-4, 5):
        bx = float(W * 0.5 + k * W * rng.uniform(0.11, 0.16))
        col = np.clip(floor_col * 2.5 + 0.004, 0, 1).tolist()
        cv2.line(lin, (int(vp_x), int(vp_y)), (int(bx), H - 1), col, 1, lineType=cv2.LINE_AA)
    for k in range(1, 5):
        t = (k / 5.0) ** 1.7
        y_l = int(horizon + t * (H - horizon))
        col = np.clip(floor_col * 2.2 + 0.004, 0, 1).tolist()
        cv2.line(lin, (0, y_l), (W - 1, y_l), col, 1, lineType=cv2.LINE_AA)

    # high-contrast overhead spotlights (elliptical gaussian pools on wall/floor)
    n_spots = int(rng.integers(2, 5))
    for _ in range(n_spots):
        sx = float(rng.uniform(0.12, 0.88) * W)
        sy = float(rng.uniform(0.12, 0.78) * H)
        rx = float(rng.uniform(0.05, 0.16) * W)
        ry = float(rng.uniform(0.05, 0.14) * H)
        tint = np.array([
            rng.uniform(0.75, 1.0),  # B
            rng.uniform(0.82, 1.0),  # G
            rng.uniform(0.88, 1.0),  # R
        ], dtype=np.float32)
        if rng.random() < 0.35:
            tint = np.array([1.0, 0.8, 0.62], dtype=np.float32)  # warm tungsten
        elif rng.random() < 0.35:
            tint = np.array([0.75, 0.9, 1.0], dtype=np.float32)  # cool arena LED
        amp = float(rng.uniform(0.06, 0.20))
        g = np.exp(-0.5 * (((xx - sx) / rx) ** 2 + ((yy - sy) / ry) ** 2))
        lin += g[..., None] * tint[None, None, :] * amp

    # subtle volumetric cone streaks from ceiling
    for _ in range(int(rng.integers(1, 3))):
        x_top = float(rng.uniform(0.15, 0.85) * W)
        x_bot = x_top + float(rng.uniform(-0.12, 0.12) * W)
        cone = np.zeros((H, W), dtype=np.float32)
        cv2.fillPoly(cone, [np.array([
            [int(x_top - 0.02 * W), 0], [int(x_top + 0.02 * W), 0],
            [int(x_bot + 0.10 * W), horizon], [int(x_bot - 0.10 * W), horizon],
        ], dtype=np.int32)], 1.0)
        cone = cv2.GaussianBlur(cone, (0, 0), sigmaX=max(2.0, 0.025 * W), sigmaY=max(2.0, 0.02 * H))
        lin += cone[..., None] * np.array([0.75, 0.85, 1.0], dtype=np.float32)[None, None, :] * 0.035

    # intrinsic arena red/blue pulse light bars in background
    if with_strips:
        n_bg_strips = int(rng.integers(1, 3))
        lin, _ = add_light_strips_linear(lin, rng, n_strips=n_bg_strips, strength=float(rng.uniform(0.65, 1.0)))

    # vignette + faint haze + sensor noise
    vign = 1.0 - 0.35 * (((xn - 0.5) * 1.25) ** 2 + ((yn - 0.5) * 1.25) ** 2)
    lin *= np.clip(vign, 0.35, 1.0)[..., None]
    lin += rng.normal(0.0, 0.0035, size=(H, W, 3)).astype(np.float32)
    lin = np.clip(lin, 0.0, 1.0)
    return linear_to_srgb(lin)


def list_background_images(bg_dir: Path | str) -> List[Path]:
    d = Path(bg_dir)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def load_external_background(
    bg_dir: Path | str,
    width: int,
    height: int,
    rng: np.random.Generator,
) -> Optional[np.ndarray]:
    """Load a random image from ``bg_dir`` (cover-resize + crop) as uint8 BGR, or None."""
    files = list_background_images(bg_dir)
    if not files:
        return None
    for _ in range(min(8, len(files))):
        p = files[int(rng.integers(0, len(files)))]
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h0, w0 = img.shape[:2]
        scale = max(width / float(w0), height / float(h0))
        nw, nh = max(width, int(math.ceil(w0 * scale))), max(height, int(math.ceil(h0 * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x0 = int(rng.integers(0, max(1, nw - width + 1)))
        y0 = int(rng.integers(0, max(1, nh - height + 1)))
        crop = resized[y0:y0 + height, x0:x0 + width]
        if crop.shape[0] != height or crop.shape[1] != width:
            crop = cv2.resize(crop, (width, height))
        # adapt external background to dark-field exposure while retaining bright emitters
        lin = srgb_to_linear(crop)
        lin = darken_environment_linear(lin, None, non_emissive_scale=0.55)[0]
        return linear_to_srgb(np.clip(lin, 0, 1))
    return None


# ---------------------------------------------------------------------------
# Armor cutout with soft feather mask + linear additive halo
# ---------------------------------------------------------------------------

def extract_armor_cutout(
    img_bgr: np.ndarray,
    quad_px: np.ndarray,
    color_name: str,
    target_width: float,
    darken_non_emissive: float = 0.32,
    mask_expand_margin: float = 0.10,
    halo_strength: float = 0.75,
    halo_sigma_frac: float = 0.085,
) -> Dict[str, Any]:
    """Cut out armor + local chassis and rescale so the apparent quad width = target_width.

    Non-emissive environment pixels inside the cutout are dark-exposed (linear light),
    LED emission stays bright; a linear-light additive halo is extracted separately.
    Returns a dict with ``fg_lin``/``alpha``/``halo_lin``(resized patch), ``quad_local``
    (scaled quad coordinates inside the patch), patch size, and geometry metadata.
    """
    if img_bgr is None or img_bgr.ndim != 3:
        raise ValueError("img_bgr 必须为 [H,W,3]")
    if color_name not in COLOR_NAMES:
        raise ValueError(f"未知颜色: {color_name}")
    tw = float(target_width)
    if tw <= 0:
        raise ValueError("target_width 必须 > 0")
    H, W = img_bgr.shape[:2]
    quad = np.asarray(quad_px, dtype=np.float64).reshape(4, 2)
    err = validate_quad_canonical(quad, W, H, check_bounds=False)
    if err is not None:
        raise ValueError(f"非法四点 quad: {err}")
    w, h = quad_apparent_wh(quad)
    if w < 1.0 or h < 1.0:
        raise ValueError(f"退化 quad: w={w}, h={h}")

    # local crop around armor + surrounding chassis
    pad_x = max(6.0, 0.45 * w)
    pad_y = max(6.0, 0.42 * h)
    x0 = int(max(0, math.floor(float(quad[:, 0].min()) - pad_x)))
    y0 = int(max(0, math.floor(float(quad[:, 1].min()) - pad_y)))
    x1 = int(min(W, math.ceil(float(quad[:, 0].max()) + pad_x)))
    y1 = int(min(H, math.ceil(float(quad[:, 1].max()) + pad_y)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("cutout crop 尺寸过小")
    crop = img_bgr[y0:y1, x0:x1]
    Ch, Cw = crop.shape[:2]

    quad_local = quad - np.array([x0, y0], dtype=np.float64)
    # soft polygon mask covering armor + local chassis (expand the quad around its centroid)
    exp_quad = expand_quad(quad_local, float(mask_expand_margin))
    mask = np.zeros((Ch, Cw), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.rint(exp_quad).astype(np.int32), 1.0)
    feather_sigma = max(1.0, 0.055 * w)
    alpha = cv2.GaussianBlur(mask, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

    lin = srgb_to_linear(crop)
    fg_lin, led = darken_environment_linear(lin, color_name, non_emissive_scale=darken_non_emissive)
    # illuminate color-matched halo separately in linear light (additive)
    halo_sigma = max(1.2, halo_sigma_frac * w)
    glow_src = lin * led[..., None]
    halo_lin = cv2.GaussianBlur(glow_src, (0, 0), sigmaX=halo_sigma, sigmaY=halo_sigma)
    halo_lin = np.clip(halo_lin * float(halo_strength), 0.0, 1.0).astype(np.float32)

    # rescale patch to target apparent width (exact pixel-centre keypoint mapping)
    scale = tw / w
    W2 = max(4, int(round(Cw * scale)))
    H2 = max(4, int(round(Ch * scale)))
    sx = W2 / float(Cw)
    sy = H2 / float(Ch)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    fg_s = cv2.resize(fg_lin, (W2, H2), interpolation=interp)
    alpha_s = cv2.resize(alpha, (W2, H2), interpolation=interp)
    halo_s = cv2.resize(halo_lin, (W2, H2), interpolation=interp)
    q_s = quad_local.copy()
    q_s[:, 0] = (q_s[:, 0] + 0.5) * sx - 0.5
    q_s[:, 1] = (q_s[:, 1] + 0.5) * sy - 0.5
    return {
        "fg_lin": np.clip(fg_s, 0.0, 1.0).astype(np.float32),
        "alpha": np.clip(alpha_s, 0.0, 1.0).astype(np.float32),
        "halo_lin": halo_s.astype(np.float32),
        "quad_local": q_s,
        "patch_hw": [int(H2), int(W2)],
        "source_quad_px": quad,
        "source_crop_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "source_width_px": float(w),
        "target_width_px": float(tw),
        "scale": float(scale),
        "color_name": color_name,
        "darken_non_emissive": float(darken_non_emissive),
        "halo_strength": float(halo_strength),
    }


def _paste_cutout_linear(
    scene_lin: np.ndarray,
    cutout: Dict[str, Any],
    paste_xy: Tuple[int, int],
    halo_gain: float = 1.0,
) -> np.ndarray:
    """Paste a cutout patch into the linear scene at integer (x, y); returns scene quad."""
    H, W = scene_lin.shape[:2]
    px, py = int(paste_xy[0]), int(paste_xy[1])
    fg = cutout["fg_lin"]
    alpha = cutout["alpha"]
    halo = cutout["halo_lin"]
    ph, pw = fg.shape[:2]
    # clip patch to scene bounds
    sx0 = max(0, -px)
    sy0 = max(0, -py)
    dx0 = max(0, px)
    dy0 = max(0, py)
    dx1 = min(W, px + pw)
    dy1 = min(H, py + ph)
    if dx1 <= dx0 or dy1 <= dy0:
        raise ValueError("cutout 完全落在场景外")
    w_use = dx1 - dx0
    h_use = dy1 - dy0
    fg_c = fg[sy0:sy0 + h_use, sx0:sx0 + w_use]
    a_c = alpha[sy0:sy0 + h_use, sx0:sx0 + w_use][..., None]
    halo_c = halo[sy0:sy0 + h_use, sx0:sx0 + w_use]
    region = scene_lin[dy0:dy1, dx0:dx1]
    region = np.clip(region + halo_c * float(halo_gain), 0.0, None)
    region = region * (1.0 - a_c) + fg_c * a_c
    scene_lin[dy0:dy1, dx0:dx1] = region.astype(np.float32)
    q = cutout["quad_local"].copy()
    q[:, 0] += float(px)
    q[:, 1] += float(py)
    return q


# ---------------------------------------------------------------------------
# Interference injection: floor mirror ghost + corner occlusion
# ---------------------------------------------------------------------------

def add_floor_mirror_ghost_linear(
    scene_lin: np.ndarray,
    quad_px: np.ndarray,
    rng: np.random.Generator,
    strength: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Add a vertical upside-down floor reflection ghost below the armor (never labelled)."""
    H, W = scene_lin.shape[:2]
    q = np.asarray(quad_px, dtype=np.float64).reshape(4, 2)
    w, h = quad_apparent_wh(q)
    x0 = int(max(0, math.floor(float(q[:, 0].min()) - 0.10 * w)))
    x1 = int(min(W, math.ceil(float(q[:, 0].max()) + 0.10 * w)))
    y0 = int(max(0, math.floor(float(q[:, 1].min()) - 0.05 * h)))
    y1 = int(min(H, math.ceil(float(q[:, 1].max()) + 0.05 * h)))
    info: Dict[str, Any] = {"applied": False}
    if x1 - x0 < 4 or y1 - y0 < 4:
        return scene_lin, info
    crop = scene_lin[y0:y1, x0:x1]
    flipped = cv2.flip(crop, 0)  # top-bottom flip (vertical mirror)
    maxc = crop.max(axis=2)
    emit_w = np.clip((maxc - 0.06) / 0.45, 0.0, 1.0).astype(np.float32)
    emit_w = cv2.GaussianBlur(emit_w, (0, 0), sigmaX=max(1.0, 0.035 * w), sigmaY=max(1.0, 0.035 * w))
    gh, gw = flipped.shape[:2]
    fade = np.linspace(1.0, 0.18, gh, dtype=np.float32)[:, None]
    # slightly blur the reflection like a semi-gloss floor
    ghost = cv2.GaussianBlur(flipped, (0, 0), sigmaX=max(0.6, 0.012 * w), sigmaY=max(0.6, 0.02 * h))
    ghost = ghost * emit_w[..., None] * fade[..., None]
    st = float(rng.uniform(0.42, 0.68)) if strength is None else float(strength)
    ghost *= st
    gap = int(rng.integers(2, max(3, int(0.10 * h) + 3)))
    gy0 = int(round(float(q[:, 1].max()) + gap))
    # clip vertically to available space below the armor
    avail = H - gy0
    if avail < max(4, int(0.25 * h)):
        info["reason"] = "no_space_below"
        return scene_lin, info
    h_use = min(gh, avail)
    gw_use = min(gw, W - x0)
    if gw_use <= 0 or h_use <= 0:
        return scene_lin, info
    region = scene_lin[gy0:gy0 + h_use, x0:x0 + gw_use]
    scene_lin[gy0:gy0 + h_use, x0:x0 + gw_use] = np.clip(
        region + ghost[:h_use, :gw_use] * (1.0 - 0.0), 0.0, None
    )
    info = {
        "applied": True,
        "ghost_rect_xyxy": [int(x0), int(gy0), int(x0 + gw_use), int(gy0 + h_use)],
        "flip": "vertical_flipud",
        "strength": round(st, 3),
        "gap_px": int(gap),
    }
    return scene_lin, info


def _polygon_area(poly: np.ndarray) -> float:
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return float(0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))


def occlusion_fraction(poly: np.ndarray, quad: np.ndarray) -> float:
    """Area fraction of armor quad covered by an occluder polygon."""
    a, _ = cv2.intersectConvexConvex(
        np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2),
        np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2),
    )
    qa = _polygon_area(quad)
    return float(a / qa) if qa > 1e-9 else 0.0


def make_corner_occluder_polygon(
    quad_px: np.ndarray,
    img_shape_hw: Tuple[int, int],
    rng: np.random.Generator,
    ratio_range: Tuple[float, float] = OCCLUSION_RATIO_RANGE,
) -> Tuple[np.ndarray, float]:
    """Build a dark foreground polygon occluding 10%-25% of one armor corner/edge.

    The polygon extends outward from the chosen corner (gun barrel / fender) and is
    parametrised in the corner's edge coordinates so its intersection with the armor is
    a clean corner rectangle; the cut depth is solved by bisection using the exact
    convex-polygon intersection area.
    """
    q = np.asarray(quad_px, dtype=np.float64).reshape(4, 2)
    H, W = int(img_shape_hw[0]), int(img_shape_hw[1])
    r_lo, r_hi = float(ratio_range[0]), float(ratio_range[1])
    if not (0.0 < r_lo <= r_hi < 1.0):
        raise ValueError(f"非法遮挡比例范围: {ratio_range}")
    target = float(rng.uniform(r_lo, r_hi))
    corner = int(rng.integers(0, 4))
    Pc = q[corner]
    e1 = q[(corner + 1) % 4] - Pc  # clockwise next edge
    e2 = q[(corner - 1) % 4] - Pc  # previous edge
    f1 = float(rng.uniform(0.35, 0.70))

    def _poly_for(f2: float, ext: float = 0.75) -> np.ndarray:
        uv = np.array([[-ext, -ext], [f1, -ext], [f1, f2], [-ext, f2]], dtype=np.float64)
        return Pc[None, :] + uv[:, :1] * e1[None, :] + uv[:, 1:] * e2[None, :]

    lo, hi = 0.02, 0.95
    # ensure ratio_hi covers target
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        frac = occlusion_fraction(_poly_for(mid), q)
        if frac < target:
            lo = mid
        else:
            hi = mid
    f2 = 0.5 * (lo + hi)
    poly = _poly_for(f2)
    # extend outward so the occluder looks like a scene object entering from a corner
    # (the extension does not change intersection with the armor quad)
    out_dir = Pc - q.mean(axis=0)
    nrm = float(np.linalg.norm(out_dir))
    if nrm > 1e-6:
        out_dir = out_dir / nrm
        ext_len = 0.8 * max(quad_apparent_wh(q))
        poly = np.vstack([poly, Pc + out_dir * ext_len])
    # convex hull keeps polygon simple; intersection with armor still exact
    hull = cv2.convexHull(poly.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    frac = occlusion_fraction(hull, q)
    # clamp/retry if hull or bounds changed ratio drastically
    if not (r_lo - 0.03 <= frac <= r_hi + 0.03):
        frac = float(np.clip(frac, r_lo, r_hi))
    # ensure polygon touches image bounds inside
    hull[:, 0] = np.clip(hull[:, 0], -0.2 * W, W + 0.2 * W)
    hull[:, 1] = np.clip(hull[:, 1], -0.2 * H, H + 0.2 * H)
    frac = occlusion_fraction(hull, q)
    return hull.astype(np.float32), float(frac)


def apply_dark_occluder_linear(
    scene_lin: np.ndarray,
    occluder_poly: np.ndarray,
    rng: np.random.Generator,
    opacity: float = 0.95,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render the dark occluder polygon (gun barrel / fender) in foreground linear light."""
    H, W = scene_lin.shape[:2]
    poly = np.asarray(occluder_poly, dtype=np.float32).reshape(-1, 2)
    mask = np.zeros((H, W), dtype=np.float32)
    cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 1.0)
    if mask.sum() < 1.0:
        return scene_lin, {"applied": False}
    # soft edge
    soft = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(0.6, 0.004 * W), sigmaY=max(0.6, 0.004 * W))
    a = np.clip(soft * float(opacity), 0.0, 1.0)[..., None]
    # dark metal with slight gradient + faint rim highlight
    base = np.array([0.010, 0.012, 0.015], dtype=np.float32) * float(rng.uniform(0.6, 1.3))
    grad = np.linspace(0.7, 1.25, H, dtype=np.float32)[:, None, None]
    noise = rng.normal(0.0, 0.002, size=(H, W, 1)).astype(np.float32)
    occ = np.clip(base[None, None, :] * grad + noise, 0.0, 1.0)
    edge = cv2.Canny((mask * 255).astype(np.uint8), 50, 150).astype(np.float32) / 255.0
    edge = cv2.GaussianBlur(edge, (0, 0), sigmaX=1.0, sigmaY=1.0)
    occ = np.clip(occ + edge[..., None] * np.array([0.035, 0.04, 0.045], dtype=np.float32), 0.0, 1.0)
    out = scene_lin * (1.0 - a) + occ * a
    return out.astype(np.float32), {
        "applied": True,
        "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in poly],
        "mask_fraction": round(float(mask.mean()), 5),
    }


# ---------------------------------------------------------------------------
# High-level dark-arena Copy-Paste scene composition
# ---------------------------------------------------------------------------

def pick_target_width(rng: np.random.Generator, small_prob: float = 0.5) -> float:
    """Sample a target apparent armor width (px): 6mm far 14-48 or normal 48-120."""
    if rng.random() < float(small_prob):
        return float(rng.uniform(*SMALL_TARGET_WIDTH_RANGE))
    return float(rng.uniform(*NORMAL_TARGET_WIDTH_RANGE))


def compose_dark_arena_scene(
    plates: Sequence[Dict[str, Any]],
    background: Optional[np.ndarray] = None,
    bg_dir: Optional[Path | str] = None,
    scene_size: Tuple[int, int] = DEFAULT_SCENE_SIZE,
    seed: int = 0,
    dual_gap_px: Optional[float] = None,
    inject_strips: bool = True,
    strip_count: Optional[int] = None,
    inject_ghost: bool = True,
    inject_occlusion: bool = False,
    occlusion_ratio_range: Tuple[float, float] = OCCLUSION_RATIO_RANGE,
    darken_non_emissive: float = 0.32,
    halo_strength: float = 0.75,
) -> Dict[str, Any]:
    """Compose 1-2 real armor plates onto a dark-arena background with interferences.

    Each plate dict requires: ``source_img`` (uint8 BGR), ``quad_px`` (4x2),
    ``identity`` (e.g. 'd4'), ``color_name`` ('red'|'blue'), and optionally
    ``target_width`` (px), ``source_frame_id``, ``source_split``, ``instance_id``.
    Returns dict with ``image`` (uint8 BGR), ``instances`` (list of dicts with exact
    transformed ``quad_px`` + labels), and ``meta``.
    """
    if not plates or len(plates) > 2:
        raise ValueError("compose_dark_arena_scene 需要 1 或 2 个 plate")
    rng = np.random.default_rng(int(seed) + 9001)
    # background selection
    bg_kind = "procedural"
    if background is None and bg_dir is not None:
        w_sz, h_sz = int(scene_size[0]), int(scene_size[1])
        loaded = load_external_background(bg_dir, w_sz, h_sz, rng)
        if loaded is not None:
            background = loaded
            bg_kind = "external"
    if background is None:
        background = generate_dark_arena_background(scene_size[0], scene_size[1], seed=int(seed))
    bg = np.ascontiguousarray(background)
    H, W = bg.shape[:2]
    scene_lin = srgb_to_linear(bg).astype(np.float32)

    strips_meta: List[Dict[str, Any]] = []
    if inject_strips:
        n_st = int(strip_count) if strip_count is not None else int(rng.integers(1, 4))
        if n_st > 0:
            scene_lin, strips_meta = add_light_strips_linear(scene_lin, rng, n_strips=n_st,
                                                             strength=float(rng.uniform(0.75, 1.15)))

    # build cutouts
    cutouts: List[Dict[str, Any]] = []
    for plate in plates:
        ident = str(plate.get("identity", "unknown"))
        if ident not in IDENTITY_NAMES:
            raise ValueError(f"未知 identity: {ident}")
        color = str(plate.get("color_name", "red"))
        if color not in COLOR_NAMES:
            raise ValueError(f"未知 color: {color}")
        tw = plate.get("target_width")
        if tw is None:
            tw = pick_target_width(rng, small_prob=0.5)
        cut = extract_armor_cutout(
            plate["source_img"], plate["quad_px"], color, float(tw),
            darken_non_emissive=darken_non_emissive, halo_strength=halo_strength,
        )
        cut["_plate"] = plate
        cutouts.append(cut)

    pasted: List[Dict[str, Any]] = []
    dual_gap_used = None
    if len(cutouts) == 1:
        cut = cutouts[0]
        ph, pw = cut["patch_hw"]
        # random placement keeping sample inside scene with a small margin
        if pw >= W or ph >= H:
            # shrink patch if scene is tiny
            shrink = min((W - 8) / float(pw), (H - 8) / float(ph))
            if shrink <= 0:
                raise ValueError("背景尺寸过小，无法粘贴 cutout")
            for key in ("fg_lin", "halo_lin"):
                cut[key] = cv2.resize(cut[key], (max(4, int(pw * shrink)), max(4, int(ph * shrink))), interpolation=cv2.INTER_AREA)
            cut["alpha"] = cv2.resize(cut["alpha"], (cut["fg_lin"].shape[1], cut["fg_lin"].shape[0]), interpolation=cv2.INTER_AREA)
            cut["quad_local"] *= shrink
            ph, pw = cut["fg_lin"].shape[:2]
            cut["patch_hw"] = [ph, pw]
        px = int(rng.integers(0, max(1, W - pw + 1)))
        py = int(rng.integers(0, max(1, H - ph + 1)))
        q_scene = _paste_cutout_linear(scene_lin, cut, (px, py))
        pasted.append({"cutout": cut, "paste_xy": [px, py], "quad_px": q_scene})
    else:
        gap = float(dual_gap_px) if dual_gap_px is not None else float(rng.uniform(*DUAL_PLATE_GAP_RANGE))
        gap = float(np.clip(gap, DUAL_PLATE_GAP_RANGE[0], DUAL_PLATE_GAP_RANGE[1]))
        dual_gap_used = gap
        c1, c2 = cutouts[0], cutouts[1]
        (ph1, pw1), (ph2, pw2) = c1["patch_hw"], c2["patch_hw"]
        # shrink if needed to fit two side-by-side with gap
        max_total_w = W - 16
        if pw1 + gap + pw2 > max_total_w:
            shrink = max_total_w / float(pw1 + gap + pw2)
            for cut in (c1, c2):
                ph, pw = cut["patch_hw"]
                nw, nh = max(4, int(pw * shrink)), max(4, int(ph * shrink))
                cut["fg_lin"] = cv2.resize(cut["fg_lin"], (nw, nh), interpolation=cv2.INTER_AREA)
                cut["halo_lin"] = cv2.resize(cut["halo_lin"], (nw, nh), interpolation=cv2.INTER_AREA)
                cut["alpha"] = cv2.resize(cut["alpha"], (nw, nh), interpolation=cv2.INTER_AREA)
                cut["quad_local"] *= shrink
                cut["patch_hw"] = [nh, nw]
            ph1, pw1 = c1["patch_hw"]
            ph2, pw2 = c2["patch_hw"]
            gap = max(1.0, gap * shrink)
            dual_gap_used = gap
        # armor bbox relative to patch (scaled quads)
        q1l, q2l = c1["quad_local"], c2["quad_local"]
        a1x0, a1x1 = float(q1l[:, 0].min()), float(q1l[:, 0].max())
        a2x0, a2x1 = float(q2l[:, 0].min()), float(q2l[:, 0].max())
        total_span = (a1x1 - a1x0) + gap + (a2x1 - a2x0)
        # choose desired armor left x of plate 1 so both fit
        min_px1 = int(max(0, math.ceil(-a1x0)))
        max_px1 = int(math.floor(W - 1 - a2x1 + (a2x0 - gap - a1x1)))
        if max_px1 < min_px1:
            px1 = min_px1
        else:
            px1 = int(rng.integers(min_px1, max_px1 + 1))
        px2 = int(round(px1 + a1x1 + gap - a2x0))
        # vertical placement: center both armor quads aligned with small random jitter
        ctr1_y = 0.5 * (float(q1l[:, 1].min()) + float(q1l[:, 1].max()))
        ctr2_y = 0.5 * (float(q2l[:, 1].min()) + float(q2l[:, 1].max()))
        target_cy = float(rng.uniform(0.28 * H, 0.68 * H))
        py1 = int(round(target_cy - ctr1_y))
        max_jitter = max(2, int(0.12 * min(ph1, ph2)))
        jitter = int(rng.integers(-max_jitter, max_jitter + 1))
        py2 = int(round(target_cy - ctr2_y + jitter))
        py1 = int(np.clip(py1, 0, max(0, H - ph1)))
        py2 = int(np.clip(py2, 0, max(0, H - ph2)))
        px1 = int(np.clip(px1, 0, max(0, W - pw1)))
        px2 = int(np.clip(px2, 0, max(0, W - pw2)))
        q1s = _paste_cutout_linear(scene_lin, c1, (px1, py1))
        q2s = _paste_cutout_linear(scene_lin, c2, (px2, py2))
        pasted.append({"cutout": c1, "paste_xy": [px1, py1], "quad_px": q1s})
        pasted.append({"cutout": c2, "paste_xy": [px2, py2], "quad_px": q2s})

    # floor mirror ghost under one plate (never labelled)
    ghost_meta: Dict[str, Any] = {"applied": False}
    if inject_ghost:
        g_idx = 0 if len(pasted) == 1 else int(rng.integers(0, len(pasted)))
        scene_lin, ghost_meta = add_floor_mirror_ghost_linear(scene_lin, pasted[g_idx]["quad_px"], rng)

    # corner/edge dark occlusion on one plate (10%-25% of armor area)
    occ_meta: Dict[str, Any] = {"applied": False}
    if inject_occlusion:
        o_idx = int(rng.integers(0, len(pasted)))
        poly, frac = make_corner_occluder_polygon(
            pasted[o_idx]["quad_px"], (H, W), rng, ratio_range=occlusion_ratio_range
        )
        scene_lin, occ_render = apply_dark_occluder_linear(scene_lin, poly, rng)
        occ_meta = {
            "applied": bool(occ_render.get("applied", False)),
            "target_instance_index": int(o_idx),
            "occlusion_fraction": round(float(frac), 4),
            "polygon": occ_render.get("polygon", []),
        }

    scene_lin = np.clip(scene_lin, 0.0, 1.0)
    scene_u8 = linear_to_srgb(scene_lin)

    instances: List[Dict[str, Any]] = []
    for i, p in enumerate(pasted):
        cut = p["cutout"]
        plate = cut["_plate"]
        instances.append({
            "instance_id": i,
            "quad_px": [[round(float(x), 4), round(float(y), 4)] for x, y in p["quad_px"]],
            "identity": str(plate.get("identity", "unknown")),
            "color_name": str(plate.get("color_name", cut["color_name"])),
            "validity": "armor",
            "readability": "readable",
            "display": "normal",
            "orientation": "0deg",
            "target_width_px": round(float(cut["target_width_px"]), 3),
            "apparent_wh_px": [round(float(v), 3) for v in quad_apparent_wh(p["quad_px"])],
            "source_frame_id": plate.get("source_frame_id"),
            "source_split": plate.get("source_split"),
            "source_instance_id": plate.get("source_instance_id"),
            "paste_xy": p["paste_xy"],
            "source_quad_px": [[round(float(x), 4), round(float(y), 4)] for x, y in plate["quad_px"]],
        })
    meta = {
        "seed": int(seed),
        "background_kind": bg_kind,
        "scene_hw": [int(H), int(W)],
        "dual_plate": len(pasted) == 2,
        "dual_gap_px": None if dual_gap_used is None else round(float(dual_gap_used), 3),
        "strip_count": len(strips_meta),
        "strips": strips_meta,
        "ghost": ghost_meta,
        "occlusion": occ_meta,
        "darken_non_emissive": float(darken_non_emissive),
        "halo_strength": float(halo_strength),
    }
    return {"image": scene_u8, "instances": instances, "meta": meta}


__all__ = [
    "SMALL_TARGET_WIDTH_RANGE",
    "NORMAL_TARGET_WIDTH_RANGE",
    "DUAL_PLATE_GAP_RANGE",
    "OCCLUSION_RATIO_RANGE",
    "DEFAULT_SCENE_SIZE",
    "led_emissive_mask_linear",
    "darken_environment_linear",
    "add_light_strips_linear",
    "generate_dark_arena_background",
    "list_background_images",
    "load_external_background",
    "extract_armor_cutout",
    "add_floor_mirror_ghost_linear",
    "occlusion_fraction",
    "make_corner_occluder_polygon",
    "apply_dark_occluder_linear",
    "pick_target_width",
    "compose_dark_arena_scene",
]
