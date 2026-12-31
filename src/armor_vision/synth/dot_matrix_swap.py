# -*- coding: utf-8 -*-
"""Physical dot-matrix Digit-Swap and display-state synthesis on real armor plates.

Based on the official high-resolution LED layouts:
  * ``picture/微信图片_20261231120813_45_2.jpg`` (digits: 13 x 11 dot-matrix grid,
    stroke width 2-3 LEDs; d4 refined against the averaged real 48x48 LED response),
  * ``picture/基地和前哨战.jpg`` (Appendix 7/8: ``base`` 14 x 12 symmetric three-tower
    castle outline and ``outpost`` 12 x 12 symmetric watchtower outline, restored
    dot-for-dot on the same physical single-LED grid),
  * ``picture/截图 2026-12-31 12-11-31.png`` (official CAD 111 x 96 mm, 101 x 86 mm
    straight section, 5 mm 45-degree chamfers).
LEDs are rendered with a bright white/warm-white over-exposed core plus a coloured
red/blue Gaussian halo in **linear light**, auto-matched to the measured border
brightness / hue / dot clarity / noise of the source plate.

Pipeline on a real annotated armor plate:
  1. Perspective-rectify the plate to a canonical square (margin 12%-15% context).
  2. Erase the original digit (and its residual glow) by reconstructing the dark inner
     panel from a robust local background plane + texture noise; the real LED border and
     shell are preserved.
  3. Render a new glyph (d1,d2,d3,d4,d5,d7,outpost,base or random unknown pattern), or
     synthesize display states: ``off`` (grey/off armor) or ``hit_flash`` (white flash).
  4. Output either a 48x48 rectified ROI (margin 12%-15%) or paste the edited plate back
     into the full scene via the inverse homography H^-1 (for Stage 1 images).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from armor_vision.augment.optical_aug import linear_to_srgb, srgb_to_linear
from armor_vision.data.export_datasets import expand_quad, quad_apparent_wh, validate_quad_canonical, warp_quad_to_roi
from armor_vision.labels import (
    COLOR_NAMES,
    DISPLAY_NAMES,
    IDENTITY_NAMES,
    IDENTITY_TO_ID,
    READABILITY_NAMES,
    VALIDITY_NAMES,
)

# ---------------------------------------------------------------------------
# Physical dot-matrix font (official LED grid, digits 13 x 11, base 14 x 12, outpost 12 x 12)
# ---------------------------------------------------------------------------

# Maximum glyph canvas (official base spans 14 LED columns x 12 LED rows; outpost 12 x 12).
GRID_W = 14
GRID_H = 12
UNKNOWN_GRID_W = 13
UNKNOWN_GRID_H = 11
ROI_MARGIN_DEFAULT = 0.13

# 11-column digit body rows are padded with one dark column on each side -> 13 columns.
# Local columns 0..10 correspond to global columns 1..11 of the 13 x 11 digit grid.
_BODY_ROWS: Dict[str, List[str]] = {
    "d1": [
        "....###....",
        "...####....",
        "..#####....",
        ".######....",
        "....###....",
        "....###....",
        "....###....",
        "....###....",
        "....###....",
        "....###....",
        "....###....",
    ],
    "d2": [
        "..#######..",
        ".#########.",
        "........##.",
        "........##.",
        ".......###.",
        "..########.",
        "..########.",
        ".##........",
        ".##........",
        ".#########.",
        ".#########.",
    ],
    "d3": [
        ".#########.",
        ".#########.",
        ".###...###.",
        ".......###.",
        "...#######.",
        "...#######.",
        "...#######.",
        ".......###.",
        ".###...###.",
        ".#########.",
        ".#########.",
    ],
    "d4": [
        # refined against the averaged real 48x48 d4 LED response: 4-column stem
        # (global cols 7-10), 3-column diagonal, 3-row crossbar (global cols 1-10)
        "......####.",
        ".....#####.",
        "....######.",
        "...#######.",
        "..###.####.",
        ".###..####.",
        "###...####.",
        "##########.",
        "##########.",
        "##########.",
        "......####.",
    ],
    "d5": [
        ".#########.",
        ".#########.",
        ".###.......",
        ".###.......",
        ".########..",
        ".########..",
        ".......###.",
        ".......###.",
        ".......###.",
        ".#########.",
        ".#########.",
    ],
    "d7": [
        ".#########.",
        ".#########.",
        ".......###.",
        ".......###.",
        ".......###.",
        ".......###.",
        ".......###.",
        ".......###.",
        ".......###.",
        ".......###.",
        ".......###.",
    ],
}

# Official high-resolution Appendix 7/8 patterns (picture/基地和前哨战.jpg), extracted
# dot-for-dot from the physical LED grid (single-LED outline strokes, not hand-drawn):
#   * base    = symmetric three-tower castle outline (14 LED columns x 12 rows)
#   * outpost = symmetric watchtower outline (wide base, straight upper tower; 12 x 12)
OFFICIAL_GLYPH_ROWS: Dict[str, List[str]] = {
    "base": [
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
    ],
    "outpost": [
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
    ],
}


def rows_to_bitmap(rows: Sequence[str]) -> np.ndarray:
    """Convert ASCII rows ('#' lit, '.' dark) to a boolean dot-matrix bitmap."""
    if not rows:
        raise ValueError("字模行不能为空")
    width = len(rows[0])
    if width <= 0:
        raise ValueError("字模列宽必须 > 0")
    out = np.zeros((len(rows), width), dtype=bool)
    for r, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"字模各行宽度必须一致: row{r} len={len(row)} expected={width}")
        for c, ch in enumerate(row):
            if ch not in ".#":
                raise ValueError(f"非法字模字符: {ch!r}")
            out[r, c] = ch == "#"
    return out


def _pad13(rows: Sequence[str]) -> np.ndarray:
    """Pad 11-column digit body rows with one dark column on each side -> 13 columns."""
    return rows_to_bitmap(["." + row + "." for row in rows])


def random_unknown_glyph(seed: int = 0) -> np.ndarray:
    """Generate a random geometric pattern (2-3 LED strokes) labeled ``unknown``."""
    rng = np.random.default_rng(int(seed) + 7919)
    H, W = UNKNOWN_GRID_H, UNKNOWN_GRID_W
    g = np.zeros((H, W), dtype=bool)
    # 1-3 geometric strokes (horizontal bars, vertical blocks, diagonal staircases)
    n_strokes = int(rng.integers(2, 5))
    for _ in range(n_strokes):
        kind = int(rng.integers(0, 3))
        width = int(rng.integers(2, 4))  # stroke width 2-3 LEDs
        if kind == 0:  # horizontal bar
            r0 = int(rng.integers(0, H - width + 1))
            c0 = int(rng.integers(0, W - 4))
            length = int(rng.integers(4, W - c0 + 1))
            g[r0:r0 + width, c0:c0 + length] = True
        elif kind == 1:  # vertical bar
            c0 = int(rng.integers(0, W - width + 1))
            r0 = int(rng.integers(0, H - 3))
            length = int(rng.integers(3, H - r0 + 1))
            g[r0:r0 + length, c0:c0 + width] = True
        else:  # short diagonal staircase
            r0 = int(rng.integers(0, H - 4))
            c0 = int(rng.integers(0, W - 5))
            length = int(rng.integers(3, 6))
            direction = 1 if rng.random() < 0.5 else -1
            for i in range(length):
                rr = r0 + i
                cc = c0 + (i * direction if direction > 0 else (length - 1 - i))
                if 0 <= rr < H and 0 <= cc < W - width + 1:
                    g[rr, cc:cc + width] = True
    if not g.any():
        g[H // 2, W // 2] = True
    return g


# Named glyph bitmaps + unknown random patterns
NAMED_GLYPHS: Dict[str, np.ndarray] = {
    **{k: _pad13(v) for k, v in _BODY_ROWS.items()},
    "base": rows_to_bitmap(OFFICIAL_GLYPH_ROWS["base"]),
    "outpost": rows_to_bitmap(OFFICIAL_GLYPH_ROWS["outpost"]),
}
UNKNOWN_GLYPH_VARIANTS: List[np.ndarray] = [random_unknown_glyph(1000 + i) for i in range(6)]

GLYPH_LIBRARY: Dict[str, np.ndarray] = {
    "d1": NAMED_GLYPHS["d1"],
    "d2": NAMED_GLYPHS["d2"],
    "d3": NAMED_GLYPHS["d3"],
    "d4": NAMED_GLYPHS["d4"],
    "d5": NAMED_GLYPHS["d5"],
    "d7": NAMED_GLYPHS["d7"],
    "outpost": NAMED_GLYPHS["outpost"],
    "base": NAMED_GLYPHS["base"],
    "unknown": UNKNOWN_GLYPH_VARIANTS[0].copy(),
}
DOT_GLYPHS = GLYPH_LIBRARY  # alias


def get_glyph(
    identity: str,
    variant: Optional[int] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Return an (11, 13) boolean glyph bitmap for any identity class (all 9 covered)."""
    ident = str(identity)
    if ident not in IDENTITY_NAMES:
        raise ValueError(f"未知 identity: {identity!r}，支持 {IDENTITY_NAMES}")
    if ident == "unknown":
        if seed is not None:
            return random_unknown_glyph(int(seed))
        if variant is not None:
            return UNKNOWN_GLYPH_VARIANTS[int(variant) % len(UNKNOWN_GLYPH_VARIANTS)].copy()
        return UNKNOWN_GLYPH_VARIANTS[0].copy()
    return GLYPH_LIBRARY[ident].copy()


def validate_glyph(glyph: np.ndarray) -> bool:
    g = np.asarray(glyph, dtype=bool)
    if g.ndim != 2 or g.size == 0 or not bool(g.any()):
        return False
    return 8 <= g.shape[0] <= 15 and 8 <= g.shape[1] <= 16


# Physical LED pitch inside the rectified ROI (normalized ROI coordinates, margin 0.13).
# Derived from the official 14 x 12 base / 12 x 12 outpost / 13 x 11 digit grid:
# pitch_x ~ 2.0 px and pitch_y ~ 2.36 px at 48x48; grid centre is the ROI centre.
GRID_CENTER_X = 0.495
GRID_CENTER_Y = 0.495
CELL_W_NORM = 0.54 / 13.0   # 1.994 px at 48 px ROI
CELL_H_NORM = 0.54 / 11.0   # 2.356 px at 48 px ROI
# Backwards-compatible grid box constants (13 x 11 digit layout extent)
GRID_X0 = GRID_CENTER_X - 0.5 * 13.0 * CELL_W_NORM
GRID_X1 = GRID_CENTER_X + 0.5 * 13.0 * CELL_W_NORM
GRID_Y0 = GRID_CENTER_Y - 0.5 * 11.0 * CELL_H_NORM
GRID_Y1 = GRID_CENTER_Y + 0.5 * 11.0 * CELL_H_NORM


def _inner_polygon_48() -> np.ndarray:
    """Inner dark-panel octagon in 48x48 ROI coordinates (excludes the LED border)."""
    return np.array([
        [15, 9], [33, 9], [39, 15], [39, 33],
        [33, 39], [15, 39], [9, 33], [9, 15],
    ], dtype=np.float32)


def inner_panel_mask(size: int, soft: bool = False) -> np.ndarray:
    """Binary/soft mask (uint8/float32) of the inner dark panel inside the LED border."""
    S = int(size)
    scale = S / 48.0
    poly = np.rint(_inner_polygon_48() * scale).astype(np.int32)
    mask = np.zeros((S, S), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    if soft:
        sigma = max(0.6, 0.012 * S)
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.clip(m, 0.0, 1.0).astype(np.float32)
    return mask


def outer_plate_mask(size: int, soft: bool = True) -> np.ndarray:
    """Mask of the plate + LED border octagon (for off/flash scene-paste compositing)."""
    S = int(size)
    scale = S / 48.0
    poly48 = np.array([
        [14, 3], [34, 3], [45, 14], [45, 34],
        [34, 45], [14, 45], [3, 34], [3, 14],
    ], dtype=np.float32)
    poly = np.rint(poly48 * scale).astype(np.int32)
    mask = np.zeros((S, S), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    if soft:
        sigma = max(0.6, 0.012 * S)
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.clip(m, 0.0, 1.0).astype(np.float32)
    return mask


# ---------------------------------------------------------------------------
# Style estimation from the real source plate
# ---------------------------------------------------------------------------

@dataclass
class PlateLedStyle:
    core_color_bgr: List[float]        # linear-light BGR [0..1]
    halo_color_bgr: List[float]        # linear-light BGR [0..1]
    core_gain: float
    halo_gain: float
    dot_sigma_scale: float             # core dot sigma as fraction of grid cell
    halo_sigma_scale: float            # halo gaussian sigma as fraction of grid cell
    noise_std_linear: float
    brightness: float
    sharpness: float


_CANON_COLORS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    # color -> (over-exposed warm core BGR linear, saturated halo BGR linear)
    # calibrated against measured real-ROI linear-light LED statistics:
    #   red  p95 BGR ~ (0.25, 0.30, 1.0)   blue p95 BGR ~ (1.0, 0.35, 0.07)
    "red": ((0.22, 0.40, 1.00), (0.04, 0.10, 1.00)),
    "blue": ((1.00, 0.45, 0.12), (1.00, 0.17, 0.02)),
    "grey_off": ((0.82, 0.86, 0.90), (0.35, 0.42, 0.50)),
}


def _border_ring_mask(S: int) -> np.ndarray:
    inner = inner_panel_mask(S) > 0
    yy, xx = np.mgrid[0:S, 0:S]
    pad = max(1, int(round(0.03 * S)))
    return (~inner) & (xx >= pad) & (xx <= S - 1 - pad) & (yy >= pad) & (yy <= S - 1 - pad)


def estimate_plate_style(roi_bgr: np.ndarray, color_name: str = "red") -> PlateLedStyle:
    """Measure border LED brightness/hue, dot sharpness and dark-panel noise from a real ROI."""
    color = color_name if color_name in _CANON_COLORS else "red"
    core_canon, halo_canon = _CANON_COLORS[color]
    core_canon = np.array(core_canon, dtype=np.float32)
    halo_canon = np.array(halo_canon, dtype=np.float32)
    # fall back to defaults for invalid/tiny inputs
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return PlateLedStyle(
            [float(v * 0.95) for v in core_canon], [float(v * 0.95) for v in halo_canon],
            1.0, 0.78, 0.30, 0.92, 0.004, 0.95, 0.5,
        )
    S = int(min(roi_bgr.shape[0], roi_bgr.shape[1]))
    roi = roi_bgr[:S, :S]
    lin = srgb_to_linear(roi)
    ring = _border_ring_mask(S)
    inner = inner_panel_mask(S) > 0
    brightness = 0.9
    noise_std = 0.012
    sharpness = 0.5
    halo_color = halo_canon.copy()
    if ring.any():
        vals = lin[ring]
        maxc = vals.max(axis=1)
        p95 = float(np.percentile(maxc, 95)) if maxc.size else 0.0
        if p95 > 0.05:
            brightness = float(np.clip(p95, 0.55, 1.15))
            thr = float(np.percentile(maxc, 70))
            sel = vals[maxc >= thr]
            if sel.size:
                med = np.median(sel, axis=0).astype(np.float32)
                mn = float(med.max())
                if mn > 1e-6:
                    measured = med / mn
                    # adapt toward the real hue while keeping canonical color identity stable
                    halo_color = np.clip(0.65 * halo_canon + 0.35 * measured, 0.0, 1.0)
                    halo_color = halo_color / max(float(halo_color.max()), 1e-6)
            # dot clarity proxy: high-frequency edge energy of the border ring
            gray = maxc.reshape(-1).astype(np.float32)
            # normalized contrast of the bright ring pixels
            sharpness = float(np.clip((float(np.percentile(maxc, 95)) - float(np.percentile(maxc, 25))) / 0.65, 0.2, 1.0))
    if inner.any():
        vals = lin[inner]
        maxc = vals.max(axis=1)
        if maxc.size > 8:
            thr = float(np.percentile(maxc, 55))
            dark = vals[maxc <= max(0.02, thr)]
            if dark.shape[0] >= 4:
                noise_std = float(np.clip(np.median(np.std(dark, axis=0)), 0.001, 0.010))
    dot_sigma = float(np.clip(0.30 + 0.05 * (1.0 - sharpness), 0.28, 0.36))
    halo_sigma = float(np.clip(0.92 + 0.18 * (1.0 - sharpness), 0.90, 1.10))
    core_gain = 1.0
    halo_gain = 0.80 * float(np.clip(brightness, 0.7, 1.1))
    return PlateLedStyle(
        core_color_bgr=[float(v * brightness) for v in core_canon],
        halo_color_bgr=[float(v * brightness) for v in halo_color],
        core_gain=core_gain,
        halo_gain=halo_gain,
        dot_sigma_scale=dot_sigma,
        halo_sigma_scale=halo_sigma,
        noise_std_linear=noise_std,
        brightness=float(brightness),
        sharpness=float(sharpness),
    )


# ---------------------------------------------------------------------------
# Erase original digit (clean inner-panel reconstruction)
# ---------------------------------------------------------------------------

def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - float(edge0)) / max(1e-6, float(edge1) - float(edge0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _erase_digit_linear(
    lin: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Erase digit+glow inside the inner panel in linear light; returns (erased_lin, mask)."""
    S = lin.shape[0]
    mask = inner_panel_mask(S) > 0
    out = lin.copy()
    if not mask.any():
        return out, mask
    maxc = lin.max(axis=2)
    vals = maxc[mask]
    # Background candidates = darker ~40% of panel pixels. Real panels often have a
    # diffuse coloured glow around the digit, so selecting too high a percentile would
    # re-inject the digit glow into the reconstructed background.
    thr = max(0.015, float(np.percentile(vals, 40)))
    bg = mask & (maxc <= thr)
    if int(bg.sum()) < 20:
        bg = mask & (maxc <= max(0.02, float(np.percentile(vals, 55))))
    if int(bg.sum()) < 12:
        bg = mask.copy()
    yy, xx = np.mgrid[0:S, 0:S]
    xn = (xx - S / 2.0) / max(1.0, S / 2.0)
    yn = (yy - S / 2.0) / max(1.0, S / 2.0)
    r2 = xn * xn + yn * yn
    bg_x = xn[bg]
    bg_y = yn[bg]
    bg_r2 = r2[bg]
    # smooth illumination model: c0 + cx*x + cy*y + cr*r^2 captures the darker centre and
    # brighter glow near the border without following the digit edges.
    A = np.stack([np.ones_like(bg_x), bg_x, bg_y, bg_r2 - bg_r2.mean()], axis=1)
    noise_sigmas: List[float] = []
    plane = np.zeros((S, S, 3), dtype=np.float32)
    sample_vals = lin[bg]
    for ch in range(3):
        b = sample_vals[:, ch].astype(np.float64)
        med_val = float(np.median(b))
        coeff, *_ = np.linalg.lstsq(A, b, rcond=None)
        resid = b - A @ coeff
        mad = float(np.median(np.abs(resid)))
        keep = np.abs(resid) <= max(1e-4, 2.5 * mad + 1e-5)
        if keep.sum() >= 8:
            coeff2, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
            resid = b[keep] - A[keep] @ coeff2
            coeff = coeff2
        # clamp smooth illumination to a plausible range around the sampled dark panel
        lo = max(0.0, 0.45 * med_val)
        hi = min(1.0, max(1.7 * med_val, 0.05))
        pl = coeff[0] + coeff[1] * xn + coeff[2] * yn + coeff[3] * (r2 - bg_r2.mean())
        plane[..., ch] = np.clip(pl, lo, hi).astype(np.float32)
        noise_sigmas.append(float(np.clip(np.std(resid) * 0.22, 0.0002, 0.0015)))
    noise_std = float(np.mean(noise_sigmas)) if noise_sigmas else 0.0008
    noise = rng.normal(0.0, noise_std, size=(S, S, 3)).astype(np.float32)
    if noise_std > 0:
        noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=max(0.5, 0.008 * S), sigmaY=max(0.5, 0.008 * S))
    filled = np.clip(plane + noise, 0.0, 1.0)
    out[mask] = filled[mask]
    return out, mask


def erase_digit_roi(
    roi_bgr: np.ndarray,
    seed: int = 0,
    return_mask: bool = False,
) -> Any:
    """Erase the original digit + glow from a rectified armor ROI (border untouched).

    Returns uint8 BGR erased ROI (and optional uint8 inner-panel mask).
    """
    if roi_bgr is None or roi_bgr.ndim != 3:
        raise ValueError("roi_bgr 必须为 [H,W,3] 图像")
    rng = np.random.default_rng(int(seed) + 17)
    lin = srgb_to_linear(roi_bgr)
    erased_lin, mask = _erase_digit_linear(lin, rng)
    erased = linear_to_srgb(erased_lin)
    if return_mask:
        return erased, (mask.astype(np.uint8) * 255)
    return erased


# ---------------------------------------------------------------------------
# Glyph rendering in linear light
# ---------------------------------------------------------------------------

def _gaussian_patch(sigma: float, radius: Optional[int] = None) -> np.ndarray:
    if sigma <= 1e-6:
        return np.ones((1, 1), dtype=np.float32)
    r = int(math.ceil(3.0 * sigma)) if radius is None else int(radius)
    r = max(1, r)
    ys, xs = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    return np.exp(-(xs * xs + ys * ys) / (2.0 * sigma * sigma)).astype(np.float32)


def _splat_glyph_dots(S: int, glyph: np.ndarray, sigma_px: float) -> np.ndarray:
    """Place sub-pixel Gaussian LED dots at lit glyph cells onto an S x S float canvas.

    Glyphs may have different native dot-matrix sizes (digits 13x11, base 14x12,
    outpost 12x12); each is centred on the physical LED grid with the same LED pitch.
    """
    canvas = np.zeros((S, S), dtype=np.float32)
    gh, gw = glyph.shape[:2]
    cx0 = GRID_CENTER_X * S
    cy0 = GRID_CENTER_Y * S
    cw = CELL_W_NORM * S
    ch = CELL_H_NORM * S
    patch = _gaussian_patch(float(sigma_px))
    pr = patch.shape[0] // 2
    for r in range(gh):
        cy = cy0 + (r - 0.5 * (gh - 1)) * ch
        for c in range(gw):
            if not glyph[r, c]:
                continue
            cx = cx0 + (c - 0.5 * (gw - 1)) * cw
            ix = int(round(cx))
            iy = int(round(cy))
            x0, x1 = ix - pr, ix + pr + 1
            y0, y1 = iy - pr, iy + pr + 1
            sx0, sy0 = max(0, -x0), max(0, -y0)
            dx0, dy0 = max(0, x0), max(0, y0)
            dx1, dy1 = min(S, x1), min(S, y1)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            canvas[dy0:dy1, dx0:dx1] = np.maximum(
                canvas[dy0:dy1, dx0:dx1],
                patch[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)],
            )
    return canvas


def render_glyph_linear(
    lin_bg: np.ndarray,
    identity: str,
    color_name: str,
    style: Optional[PlateLedStyle] = None,
    variant: Optional[int] = None,
    seed: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Additively render a dot-matrix glyph onto an erased linear-light ROI."""
    S = lin_bg.shape[0]
    if lin_bg.shape[1] != S:
        S = min(lin_bg.shape[0], lin_bg.shape[1])
        lin_bg = lin_bg[:S, :S]
    color = color_name if color_name in _CANON_COLORS else "red"
    st = style if style is not None else PlateLedStyle(
        [float(v * 0.95) for v in _CANON_COLORS[color][0]],
        [float(v * 0.95) for v in _CANON_COLORS[color][1]],
        1.0, 0.78, 0.30, 0.92, 0.004, 0.95, 0.5,
    )
    glyph = get_glyph(identity, variant=variant, seed=seed if identity == "unknown" and variant is None else None)
    cw = CELL_W_NORM * S
    ch = CELL_H_NORM * S
    cell = min(cw, ch)
    dot_sigma = max(0.35, float(st.dot_sigma_scale) * cell)
    halo_sigma = max(0.8, float(st.halo_sigma_scale) * cell)
    dots = _splat_glyph_dots(S, glyph, dot_sigma)
    halo_src = cv2.GaussianBlur(dots, (0, 0), sigmaX=halo_sigma, sigmaY=halo_sigma)
    # a wider soft secondary bloom keeps the colour halo visible around the digit
    halo_wide = cv2.GaussianBlur(dots, (0, 0), sigmaX=halo_sigma * 2.1, sigmaY=halo_sigma * 2.1)
    core_color = np.asarray(st.core_color_bgr, dtype=np.float32)
    halo_color = np.asarray(st.halo_color_bgr, dtype=np.float32)
    emit_core = dots[..., None] * core_color[None, None, :] * float(st.core_gain) * 1.15
    emit_halo = (
        halo_src[..., None] * halo_color[None, None, :] * float(st.halo_gain)
        + halo_wide[..., None] * halo_color[None, None, :] * float(st.halo_gain) * 0.5
    )
    emit = emit_core + emit_halo
    # keep the emission inside the dark inner panel (real digits never paint the LED border)
    panel_clip = inner_panel_mask(S, soft=True)
    emit = emit * panel_clip[..., None]
    # match real sensor/panel noise level
    rg = rng if rng is not None else np.random.default_rng(int(seed) + 101)
    noise = rg.normal(0.0, float(st.noise_std_linear), size=(S, S)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=max(0.5, 0.008 * S), sigmaY=max(0.5, 0.008 * S))
    out_lin = np.clip(lin_bg + emit + noise[..., None] * 0.3, 0.0, 1.0)
    meta = {
        "glyph_identity": identity,
        "glyph_variant": variant,
        "glyph_lit_dots": int(glyph.sum()),
        "style": {
            "core_color_bgr": [round(float(v), 4) for v in st.core_color_bgr],
            "halo_color_bgr": [round(float(v), 4) for v in st.halo_color_bgr],
            "core_gain": round(float(st.core_gain), 4),
            "halo_gain": round(float(st.halo_gain), 4),
            "dot_sigma_scale": round(float(st.dot_sigma_scale), 4),
            "halo_sigma_scale": round(float(st.halo_sigma_scale), 4),
            "noise_std_linear": round(float(st.noise_std_linear), 5),
            "brightness": round(float(st.brightness), 4),
            "sharpness": round(float(st.sharpness), 4),
        },
    }
    return out_lin, meta


# ---------------------------------------------------------------------------
# Display states: off / grey and hit_flash
# ---------------------------------------------------------------------------

def apply_off_state_linear(lin_erased: np.ndarray) -> np.ndarray:
    """Strongly attenuate border/digit emission, keep dark shell + faint ambient reflection."""
    maxc = lin_erased.max(axis=2)
    minc = lin_erased.min(axis=2)
    chroma = maxc - minc
    # emissive = bright LED or saturated coloured glow
    led_w = np.clip(_smoothstep(0.045, 0.32, maxc) * (0.55 + 0.45 * _smoothstep(0.02, 0.12, chroma)), 0.0, 1.0)
    attenuation = 1.0 - 0.93 * led_w
    off = lin_erased * attenuation[..., None]
    # grey out residual emission, keep subtle physical ambient reflection
    gray = off.mean(axis=2, keepdims=True)
    off = 0.28 * off + 0.72 * gray
    # low-level ambient reflection ~ neutral dark grey
    ambient = 0.012 * np.clip(lin_erased.mean(axis=2, keepdims=True) * 2.0, 0.0, 1.0)
    off = np.clip(off * 0.92 + ambient, 0.0, 1.0)
    return off


def apply_hit_flash_linear(lin: np.ndarray) -> np.ndarray:
    """Linear-light high-intensity near-white over-exposure pulse + outer coloured bloom."""
    S = lin.shape[0]
    maxc = lin.max(axis=2)
    emissive = np.clip(_smoothstep(0.08, 0.55, maxc), 0.0, 1.0).astype(np.float32)
    sig_core = max(1.0, 0.028 * S)
    sig_halo = max(2.0, 0.080 * S)
    core_bloom = cv2.GaussianBlur(emissive, (0, 0), sigmaX=sig_core, sigmaY=sig_core)
    halo_bloom = cv2.GaussianBlur(emissive, (0, 0), sigmaX=sig_halo, sigmaY=sig_halo)
    # neutral warm-white pulse (BGR)
    white = np.array([0.86, 0.95, 1.0], dtype=np.float32)
    pulse = white[None, None, :] * (0.92 * core_bloom[..., None] + 0.55 * halo_bloom[..., None])
    # coloured outer halo from the original plate emission
    color_halo = cv2.GaussianBlur(lin, (0, 0), sigmaX=sig_halo * 1.35, sigmaY=sig_halo * 1.35)
    out = lin * 1.12 + pulse + 0.38 * color_halo
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# ROI-level synthesis API
# ---------------------------------------------------------------------------

def _label_bundle(
    identity: str,
    color: str,
    validity: str,
    readability: str,
    display: str,
    orientation: str = "0deg",
) -> Dict[str, Any]:
    return {
        "identity_name": identity,
        "identity": int(IDENTITY_TO_ID.get(identity, IDENTITY_TO_ID["unknown"])),
        "color_name": color,
        "color": int(COLOR_NAMES.index(color)) if color in COLOR_NAMES else 2,
        "validity_name": validity,
        "validity": int(VALIDITY_NAMES.index(validity)) if validity in VALIDITY_NAMES else 0,
        "readability_name": readability,
        "readability": int(READABILITY_NAMES.index(readability)) if readability in READABILITY_NAMES else 0,
        "display_name": display,
        "display": int(DISPLAY_NAMES.index(display)) if display in DISPLAY_NAMES else 3,
        "orientation_name": orientation,
        "orientation": 0,
    }


def _digit_swap_roi_internal(
    roi_bgr: np.ndarray,
    target_identity: str,
    color_name: str,
    state: str = "normal",
    variant: Optional[int] = None,
    seed: int = 0,
    margin: float = ROI_MARGIN_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Core routine operating on a canonical rectified ROI (any square size).

    Returns (edited_roi_bgr, alpha_mask_float32, metadata).
    """
    if roi_bgr is None or roi_bgr.ndim != 3:
        raise ValueError("roi_bgr 必须为 [H,W,3]")
    st_name = str(state).lower()
    if st_name in ("hit_flash", "flash"):
        st_name = "flash"
    if st_name not in ("normal", "off", "flash"):
        raise ValueError(f"未知显示状态: {state}（支持 normal/off/flash/hit_flash）")
    if target_identity not in IDENTITY_NAMES:
        raise ValueError(f"未知 target_identity: {target_identity}")
    if color_name not in COLOR_NAMES:
        raise ValueError(f"未知 color_name: {color_name}")

    S = min(roi_bgr.shape[0], roi_bgr.shape[1])
    roi = np.ascontiguousarray(roi_bgr[:S, :S])
    rng = np.random.default_rng(int(seed) + 313)
    style = estimate_plate_style(roi, color_name if color_name != "grey_off" else "red")
    lin = srgb_to_linear(roi)
    erased_lin, inner_mask = _erase_digit_linear(lin, rng)
    res_meta: Dict[str, Any] = {
        "state": st_name,
        "margin": float(margin),
        "roi_size": int(S),
    }
    if st_name == "normal":
        rendered_lin, rmeta = render_glyph_linear(
            erased_lin, target_identity, color_name, style=style,
            variant=variant, seed=int(seed), rng=rng,
        )
        out_bgr = linear_to_srgb(rendered_lin)
        res_meta.update(rmeta)
        res_meta.update(_label_bundle(
            target_identity, color_name, "armor", "readable", "normal", "0deg"
        ))
        alpha = inner_panel_mask(S, soft=True)
    elif st_name == "off":
        off_lin = apply_off_state_linear(erased_lin)
        out_bgr = linear_to_srgb(off_lin)
        res_meta.update(_label_bundle(
            "unknown", "grey_off", "armor", "unreadable", "off", "0deg"
        ))
        alpha = outer_plate_mask(S, soft=True)
    else:  # flash
        rendered_lin, rmeta = render_glyph_linear(
            erased_lin, target_identity, color_name, style=style,
            variant=variant, seed=int(seed), rng=rng,
        )
        flash_lin = apply_hit_flash_linear(rendered_lin)
        out_bgr = linear_to_srgb(flash_lin)
        res_meta.update(rmeta)
        res_meta.update(_label_bundle(
            target_identity, color_name, "armor", "readable", "flash", "0deg"
        ))
        alpha = outer_plate_mask(S, soft=True)
    res_meta["erase_cleanliness_max_linear"] = round(float(np.max(erased_lin[inner_mask].max(axis=1))), 5) if inner_mask.any() else 0.0
    return out_bgr, alpha.astype(np.float32), res_meta


def digit_swap_roi(
    roi_bgr: np.ndarray,
    target_identity: str,
    color_name: str = "red",
    state: str = "normal",
    variant: Optional[int] = None,
    seed: int = 0,
    margin: float = ROI_MARGIN_DEFAULT,
    return_meta: bool = False,
) -> Any:
    """Digit-swap / state synthesis on a rectified square ROI (e.g. 48x48 Stage 2 ROI).

    ``state``: ``normal`` (new glyph), ``off`` (grey/off armor), ``flash`` (hit flash).
    """
    out_bgr, _alpha, meta = _digit_swap_roi_internal(
        roi_bgr, target_identity, color_name, state=state, variant=variant, seed=seed, margin=margin
    )
    if return_meta:
        return out_bgr, meta
    return out_bgr


def digit_swap_scene(
    img_bgr: np.ndarray,
    quad_px: np.ndarray,
    target_identity: str,
    color_name: str,
    state: str = "normal",
    variant: Optional[int] = None,
    seed: int = 0,
    margin: float = ROI_MARGIN_DEFAULT,
    work_size: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Digit-swap a plate inside a full scene image and paste back via H^-1.

    Returns ``(scene_out_bgr, quad_out_px, meta)``. The four-point quad is unchanged
    because only the inner panel / LED display state is modified (border & shell kept).
    """
    if img_bgr is None or img_bgr.ndim != 3:
        raise ValueError("img_bgr 必须为 [H,W,3]")
    H, W = img_bgr.shape[:2]
    quad = np.asarray(quad_px, dtype=np.float64).reshape(4, 2).copy()
    err = validate_quad_canonical(quad, W, H, check_bounds=False)
    if err is not None:
        raise ValueError(f"非法四点 quad: {err}")
    w, h = quad_apparent_wh(quad)
    if work_size is None:
        work_size = int(np.clip(round(max(w, h) * 1.25), 96, 224))
    S = int(work_size)
    eq = expand_quad(quad, margin).astype(np.float32)
    canon = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], dtype=np.float32)
    H_to_canon = cv2.getPerspectiveTransform(eq, canon)
    H_to_img = cv2.getPerspectiveTransform(canon, eq)
    canon_roi = cv2.warpPerspective(
        img_bgr, H_to_canon, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    edited, alpha, meta = _digit_swap_roi_internal(
        canon_roi, target_identity, color_name, state=state, variant=variant, seed=seed, margin=margin
    )
    warped = cv2.warpPerspective(edited, H_to_img, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    alpha_full = cv2.warpPerspective(alpha, H_to_img, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    alpha_full = np.clip(alpha_full, 0.0, 1.0)
    # restrict composition to the actual expanded-quad area to avoid any far-field sampling
    a = alpha_full[..., None]
    base = img_bgr.astype(np.float32)
    out = np.clip(base * (1.0 - a) + warped.astype(np.float32) * a, 0.0, 255.0).astype(np.uint8)
    meta = dict(meta)
    meta.update({
        "quad_px": [[round(float(v), 4) for v in p] for p in quad],
        "work_size": int(S),
        "composite_pixels": int((alpha_full > 0.05).sum()),
        "source_frame_hw": [int(H), int(W)],
    })
    return out, quad, meta


__all__ = [
    "GRID_W",
    "GRID_H",
    "NAMED_GLYPHS",
    "OFFICIAL_GLYPH_ROWS",
    "UNKNOWN_GLYPH_VARIANTS",
    "GLYPH_LIBRARY",
    "DOT_GLYPHS",
    "get_glyph",
    "random_unknown_glyph",
    "validate_glyph",
    "PlateLedStyle",
    "estimate_plate_style",
    "erase_digit_roi",
    "render_glyph_linear",
    "apply_off_state_linear",
    "apply_hit_flash_linear",
    "inner_panel_mask",
    "outer_plate_mask",
    "digit_swap_roi",
    "digit_swap_scene",
]
