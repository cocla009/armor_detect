# -*- coding: utf-8 -*-
"""Violent adversarial motion-blur generalisation engine (linear-light HDR PSF).

Three regimes, all executed in linear light (sRGB -> I^2.2 -> HDR blur -> tone-map/clip
-> sRGB) with strict zero-phase / PSF-centroid keypoint synchronisation:

  A. Foreground-only spin blur: only the armor + local chassis mask (feathered) is
     blurred with a high-length near-horizontal PSF (8-36 px, +-15 deg); the background
     stays sharp (simulates a fast-spinning target with a stabilised aiming gimbal).
  B. Global pan/swerve blur: linear or quadratic-Bezier curved PSF (5-42 px, arbitrary
     direction, optional non-uniform speed weighting) with HDR LED bloom-blur coupling
     (bright LED pixels get 2x-8x linear gain before convolution so trails stay vivid
     neon instead of grey smears).
  C. PWM stroboscopic motion trail: 1D trajectory PSF modulated by a periodic duty-cycle
     (2-5 bright/dark cycles), producing dashed / sawtooth light trails.

Keypoint synchronisation red line
---------------------------------
A PSF is a set of weighted sub-pixel offsets ``(dx_i, dy_i)``. Applying the PSF moves
every image feature by the PSF centroid ``(sum w_i dx_i, sum w_i dy_i)``. We therefore
translate all four keypoints by that exact centroid (measured from the very same PSF
used for convolution) so ground truth always locks onto the exposure midpoint and no
systematic PnP lag bias is introduced.

Images are OpenCV uint8 BGR ``[H, W, 3]``; keypoints are float ``[4, 2]``
(P0=TL, P1=TR, P2=BR, P3=BL clockwise).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from armor_vision.augment.optical_aug import linear_to_srgb, srgb_to_linear

REGIME_A_LENGTH_RANGE: Tuple[int, int] = (8, 36)
REGIME_B_LENGTH_RANGE: Tuple[int, int] = (5, 42)
REGIME_C_LENGTH_RANGE: Tuple[int, int] = (5, 42)
REGIME_A_MAX_TILT_DEG: float = 15.0
PWM_PERIODS_RANGE: Tuple[int, int] = (2, 5)
HDR_GAIN_RANGE: Tuple[float, float] = (2.0, 8.0)

# Readability auto-degradation threshold (Stage 2 readability label)
READABILITY_BLUR_RATIO: float = 0.42
NEAR_LARGE_BOX_WIDTH_PX: float = 100.0


# ---------------------------------------------------------------------------
# PSF construction (sub-pixel trajectory samples, exact centroid)
# ---------------------------------------------------------------------------

def _gaussian_smooth_weights(weights: np.ndarray, sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0.0 or weights.size < 3:
        return weights
    radius = max(1, int(math.ceil(3.0 * sigma_samples)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (xs / sigma_samples) ** 2)
    kern /= kern.sum()
    padded = np.pad(weights, (radius, radius), mode="edge")
    return np.convolve(padded, kern, mode="valid")


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    s = float(w.sum())
    if s <= 1e-12:
        w = np.ones_like(w)
        s = float(w.sum())
    return w / s


def psf_centroid(psf: Dict[str, Any]) -> Tuple[float, float]:
    """Return the exact intensity centroid (dx, dy) of a trajectory PSF in pixels."""
    samples = np.asarray(psf["samples"], dtype=np.float64).reshape(-1, 2)
    weights = np.asarray(psf["weights"], dtype=np.float64).reshape(-1)
    if weights.sum() <= 0:
        return 0.0, 0.0
    w = weights / weights.sum()
    return float((samples[:, 0] * w).sum()), float((samples[:, 1] * w).sum())


def _make_psf_object(
    samples: np.ndarray,
    weights: np.ndarray,
    *,
    regime: str,
    length: float,
    angle_deg: float,
    extras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    samples = np.asarray(samples, dtype=np.float64).reshape(-1, 2)
    weights = _normalize_weights(weights)
    psf: Dict[str, Any] = {
        "regime": regime,
        "length_px": float(length),
        "angle_deg": float(angle_deg),
        "samples": samples,
        "weights": weights,
    }
    if extras:
        psf.update(extras)
    dx, dy = psf_centroid(psf)
    psf["centroid_px"] = [round(dx, 6), round(dy, 6)]
    return psf


def make_linear_psf(
    length: float,
    angle_deg: float = 0.0,
    nonuniform: bool = False,
    seed: int = 0,
    regime: str = "B",
) -> Dict[str, Any]:
    """1D linear motion trajectory PSF (sub-pixel samples along a straight line)."""
    L = float(length)
    if L <= 0:
        raise ValueError(f"PSF 长度必须 > 0，收到 {length}")
    # ~0.35 px sample spacing keeps sub-pixel centroid accurate without huge sample lists
    n = max(3, int(math.ceil(L / 0.35)) + 1)
    t = np.linspace(-0.5, 0.5, n)
    ang = math.radians(float(angle_deg))
    ux, uy = math.cos(ang), math.sin(ang)
    samples = np.stack([t * L * ux, t * L * uy], axis=1)
    weights = np.ones(n, dtype=np.float64)
    if nonuniform:
        rng = np.random.default_rng(int(seed))
        # acceleration/deceleration ramp + slight sinusoidal mechanical vibration
        slope = float(rng.uniform(0.35, 1.3)) * (1.0 if rng.random() < 0.5 else -1.0)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        weights = 1.0 + slope * t * 1.6 + 0.25 * np.sin(2.0 * math.pi * 1.5 * t + phase)
        weights = np.maximum(weights, 0.05)
        weights = _gaussian_smooth_weights(weights, max(1.0, n / 16.0))
    return _make_psf_object(
        samples, weights, regime=regime, length=L, angle_deg=float(angle_deg),
        extras={"kind": "linear", "nonuniform": bool(nonuniform)},
    )


def _quadratic_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, t: np.ndarray) -> np.ndarray:
    tt = t[:, None]
    return (1.0 - tt) ** 2 * p0[None, :] + 2.0 * (1.0 - tt) * tt * p1[None, :] + tt ** 2 * p2[None, :]


def make_curved_psf(
    length: float,
    angle_deg: float = 0.0,
    curvature: float = 0.18,
    nonuniform: bool = False,
    seed: int = 0,
    regime: str = "B",
) -> Dict[str, Any]:
    """Quadratic-Bezier arc trajectory PSF (gimbal acceleration + mechanical jitter).

    ``curvature`` is the perpendicular control-point displacement as a fraction of
    ``length`` (signed; e.g. +-0.08..+-0.35 for mild-to-strong arc). Samples are
    resampled uniformly by arc length (~0.35 px spacing).
    """
    L = float(length)
    if L <= 0:
        raise ValueError(f"PSF 长度必须 > 0，收到 {length}")
    ang = math.radians(float(angle_deg))
    ux, uy = math.cos(ang), math.sin(ang)
    px, py = -uy, ux  # perpendicular
    p0 = np.array([-0.5 * L * ux, -0.5 * L * uy], dtype=np.float64)
    p2 = np.array([0.5 * L * ux, 0.5 * L * uy], dtype=np.float64)
    ctrl = np.array([float(curvature) * L * px, float(curvature) * L * py], dtype=np.float64)
    # dense polyline to measure arc length
    n_dense = max(64, int(math.ceil(L * 8.0)) + 1)
    t_dense = np.linspace(0.0, 1.0, n_dense)
    pts = _quadratic_bezier(p0, ctrl, p2, t_dense)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    arc_len = float(cum[-1])
    if arc_len <= 1e-9:
        raise ValueError("退化弯弧 PSF：弧长为 0")
    n = max(3, int(math.ceil(arc_len / 0.35)) + 1)
    targets = np.linspace(0.0, arc_len, n)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    samples = np.stack([xs, ys], axis=1)
    weights = np.ones(n, dtype=np.float64)
    if nonuniform:
        rng = np.random.default_rng(int(seed))
        t_norm = np.linspace(-0.5, 0.5, n)
        slope = float(rng.uniform(0.3, 1.1)) * (1.0 if rng.random() < 0.5 else -1.0)
        weights = np.maximum(0.08, 1.0 + slope * 1.5 * t_norm)
        weights = _gaussian_smooth_weights(weights, max(1.0, n / 18.0))
    return _make_psf_object(
        samples, weights, regime=regime, length=arc_len, angle_deg=float(angle_deg),
        extras={"kind": "curved", "curvature": float(curvature), "nonuniform": bool(nonuniform),
                "nominal_length_px": L},
    )


def make_pwm_psf(
    length: float,
    angle_deg: float = 0.0,
    periods: int = 3,
    duty: float = 0.5,
    phase: float = 0.0,
    nonuniform: bool = False,
    seed: int = 0,
    regime: str = "C",
) -> Dict[str, Any]:
    """PWM/TDM stroboscopic motion PSF: 1D trajectory modulated by periodic duty cycle.

    ``periods`` bright/dark cycles (2-5); each cycle is bright for ``duty`` fraction.
    """
    L = float(length)
    if L <= 0:
        raise ValueError(f"PSF 长度必须 > 0，收到 {length}")
    periods = int(periods)
    if not (PWM_PERIODS_RANGE[0] <= periods <= PWM_PERIODS_RANGE[1]):
        raise ValueError(f"PWM 周期数必须在 {PWM_PERIODS_RANGE} 内，收到 {periods}")
    duty = float(duty)
    if not (0.05 <= duty <= 0.95):
        raise ValueError(f"PWM 占空比必须在 [0.05, 0.95] 内，收到 {duty}")
    # oversample so bright gate segments remain well represented
    n = max(64, int(math.ceil(L / 0.15)) + 1, periods * 24)
    t = np.linspace(-0.5, 0.5, n)
    ang = math.radians(float(angle_deg))
    ux, uy = math.cos(ang), math.sin(ang)
    samples = np.stack([t * L * ux, t * L * uy], axis=1)
    # periodic square wave; a small smoothing avoids binary aliasing
    gate_pos = (t + 0.5) * float(periods) + float(phase)
    frac = np.mod(gate_pos, 1.0)
    gate = (frac < duty).astype(np.float64)
    # anti-alias edges slightly
    if gate.sum() < 2.0:
        gate[np.argmin(np.abs(frac - 0.5 * duty))] = 1.0
    weights = _gaussian_smooth_weights(gate, 1.0)
    if nonuniform:
        rng = np.random.default_rng(int(seed))
        weights *= 0.75 + 0.5 * rng.random(n)
    weights = _normalize_weights(weights)
    return _make_psf_object(
        samples, weights, regime=regime, length=L, angle_deg=float(angle_deg),
        extras={"kind": "pwm", "periods": periods, "duty": duty, "phase": float(phase),
                "nonuniform": bool(nonuniform)},
    )


# ---------------------------------------------------------------------------
# HDR linear-light PSF application + keypoint sync
# ---------------------------------------------------------------------------

def _as_kpts(kpts: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if kpts is None:
        return None
    arr = np.asarray(kpts, dtype=np.float64)
    if arr.shape != (4, 2):
        raise ValueError(f"keypoints 必须为 [4, 2]，收到 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("keypoints 含非有限值")
    return arr.copy()


def hdr_boost_linear(
    lin: np.ndarray,
    gain: float = 4.0,
    low_threshold: float = 0.12,
    high_threshold: float = 0.60,
) -> np.ndarray:
    """Boost bright LED pixels in linear light by 2x-8x (HDR bloom-blur coupling)."""
    g = float(gain)
    if not (HDR_GAIN_RANGE[0] - 1e-9 <= g <= HDR_GAIN_RANGE[1] + 1e-9):
        raise ValueError(f"HDR 增益必须在 {HDR_GAIN_RANGE} 内，收到 {gain}")
    if high_threshold <= low_threshold:
        raise ValueError("high_threshold 必须 > low_threshold")
    maxc = lin.max(axis=2)
    t = np.clip((maxc - float(low_threshold)) / (float(high_threshold) - float(low_threshold)), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    boost = 1.0 + (g - 1.0) * t
    return lin * boost[..., None]


def apply_psf_linear(
    lin_img: np.ndarray,
    psf: Dict[str, Any],
    border_mode: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    """Apply an arbitrary sub-pixel trajectory PSF to a float linear image (no clipping)."""
    samples = np.asarray(psf["samples"], dtype=np.float64).reshape(-1, 2)
    weights = _normalize_weights(np.asarray(psf["weights"], dtype=np.float64).reshape(-1))
    H, W = lin_img.shape[:2]
    out = np.zeros_like(lin_img, dtype=np.float32)
    for (dx, dy), w in zip(samples, weights):
        if w <= 1e-12:
            continue
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            shifted = lin_img
        else:
            M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
            shifted = cv2.warpAffine(
                lin_img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=border_mode
            )
        out += np.float32(w) * shifted
    return out


def _apply_hdr_psf(
    img: np.ndarray,
    psf: Dict[str, Any],
    hdr_gain: Optional[float] = 4.0,
) -> np.ndarray:
    lin = srgb_to_linear(img)
    if hdr_gain is not None:
        lin = hdr_boost_linear(lin, gain=float(hdr_gain))
    blurred = apply_psf_linear(lin, psf)
    return np.clip(blurred, 0.0, 1.0)


def _shift_keypoints(kpts: Optional[np.ndarray], psf: Dict[str, Any]) -> Optional[np.ndarray]:
    kp = _as_kpts(kpts)
    if kp is None:
        return None
    dx, dy = psf_centroid(psf)
    kp[:, 0] += dx
    kp[:, 1] += dy
    return kp


def _validate_length(length: float, rng: Tuple[int, int]) -> float:
    L = float(length)
    if not (rng[0] - 1e-9 <= L <= rng[1] + 1e-9):
        raise ValueError(f"运动模糊核长必须在 {rng} px 内，收到 {length}")
    return L


# ---------------------------------------------------------------------------
# Regime A: foreground-only spin blur
# ---------------------------------------------------------------------------

def make_foreground_mask(
    shape_hw: Tuple[int, int],
    kpts: np.ndarray,
    expand_x: float = 0.85,
    expand_y: float = 0.65,
    feather_frac: float = 0.10,
) -> np.ndarray:
    """Soft feathered elliptical mask covering the armor + local surrounding chassis."""
    H, W = int(shape_hw[0]), int(shape_hw[1])
    kp = _as_kpts(kpts)
    assert kp is not None
    x0, y0 = float(kp[:, 0].min()), float(kp[:, 1].min())
    x1, y1 = float(kp[:, 0].max()), float(kp[:, 1].max())
    w = x1 - x0
    h = y1 - y0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    ax = max(2.0, 0.5 * w * (1.0 + 2.0 * expand_x))
    ay = max(2.0, 0.5 * h * (1.0 + 2.0 * expand_y))
    mask = np.zeros((H, W), dtype=np.float32)
    cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (max(1, int(round(ax))), max(1, int(round(ay)))), 0.0, 0.0, 360.0, 1.0, thickness=-1)
    sigma = max(1.0, float(feather_frac) * max(ax, ay))
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def foreground_spin_blur(
    img: np.ndarray,
    kpts: Optional[np.ndarray],
    blur_len: float = 18.0,
    angle_deg: float = 0.0,
    seed: int = 0,
    mask: Optional[np.ndarray] = None,
    nonuniform: bool = False,
    hdr_gain: Optional[float] = 4.0,
    feather_frac: float = 0.10,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Regime A: blur ONLY the armor + local chassis mask; background stays sharp.

    ``angle_deg`` is constrained to +-15 deg around horizontal (fast yaw spin).
    """
    _validate_length(blur_len, REGIME_A_LENGTH_RANGE)
    angle = float(angle_deg)
    if abs(angle) > REGIME_A_MAX_TILT_DEG + 1e-9:
        raise ValueError(f"体制 A 水平/微倾角必须限制在 +-{REGIME_A_MAX_TILT_DEG} deg 内，收到 {angle}")
    kp = _as_kpts(kpts)
    H, W = img.shape[:2]
    if mask is None:
        if kp is None:
            raise ValueError("体制 A 需要 keypoints 以构造前景掩膜，或显式传入 mask")
        fg_mask = make_foreground_mask((H, W), kp, feather_frac=feather_frac)
    else:
        fg_mask = np.asarray(mask, dtype=np.float32)
        if fg_mask.shape != (H, W):
            raise ValueError(f"mask 形状必须为 {(H, W)}，收到 {fg_mask.shape}")
        fg_mask = np.clip(fg_mask, 0.0, 1.0)
    psf = make_linear_psf(float(blur_len), angle, nonuniform=bool(nonuniform), seed=int(seed), regime="A")
    lin_bg = srgb_to_linear(img)
    lin_blur = _apply_hdr_psf(img, psf, hdr_gain=hdr_gain)
    m = fg_mask[..., None]
    out_lin = np.clip(lin_blur * m + lin_bg * (1.0 - m), 0.0, 1.0)
    out = linear_to_srgb(out_lin)
    kp_out = _shift_keypoints(kp, psf)
    meta: Dict[str, Any] = {
        "regime": "A",
        "kind": "foreground_spin",
        "blur_len_px": float(blur_len),
        "angle_deg": angle,
        "psf": psf,
        "psf_centroid_px": list(psf["centroid_px"]),
        "kpt_shift_px": list(psf["centroid_px"]),
        "hdr_gain": None if hdr_gain is None else float(hdr_gain),
        "mask_coverage": float(fg_mask.mean()),
    }
    return out, kp_out, meta


# ---------------------------------------------------------------------------
# Regime B: global linear / curved HDR blur
# ---------------------------------------------------------------------------

def global_motion_blur(
    img: np.ndarray,
    kpts: Optional[np.ndarray],
    blur_len: float = 24.0,
    angle_deg: float = 0.0,
    curved: bool = False,
    curvature: float = 0.18,
    nonuniform: bool = False,
    seed: int = 0,
    hdr_gain: Optional[float] = 4.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Regime B: global HDR linear or curved (quadratic Bezier) motion blur."""
    _validate_length(blur_len, REGIME_B_LENGTH_RANGE)
    if curved:
        psf = make_curved_psf(float(blur_len), angle_deg, curvature=float(curvature),
                              nonuniform=bool(nonuniform), seed=int(seed), regime="B")
    else:
        psf = make_linear_psf(float(blur_len), angle_deg, nonuniform=bool(nonuniform),
                              seed=int(seed), regime="B")
    lin = _apply_hdr_psf(img, psf, hdr_gain=hdr_gain)
    out = linear_to_srgb(lin)
    kp_out = _shift_keypoints(_as_kpts(kpts), psf)
    meta: Dict[str, Any] = {
        "regime": "B",
        "kind": "curved_hdr" if curved else "linear_hdr",
        "blur_len_px": float(blur_len),
        "angle_deg": float(angle_deg),
        "curved": bool(curved),
        "curvature": float(curvature) if curved else 0.0,
        "nonuniform": bool(nonuniform),
        "psf": psf,
        "psf_centroid_px": list(psf["centroid_px"]),
        "kpt_shift_px": list(psf["centroid_px"]),
        "hdr_gain": None if hdr_gain is None else float(hdr_gain),
    }
    return out, kp_out, meta


# ---------------------------------------------------------------------------
# Regime C: PWM stroboscopic motion trail
# ---------------------------------------------------------------------------

def stroboscopic_motion_blur(
    img: np.ndarray,
    kpts: Optional[np.ndarray],
    blur_len: float = 24.0,
    angle_deg: float = 0.0,
    periods: int = 3,
    duty: float = 0.5,
    phase: float = 0.0,
    nonuniform: bool = False,
    seed: int = 0,
    hdr_gain: Optional[float] = 4.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Regime C: PWM/TDM stroboscopic motion trail (2-5 duty-cycle periods)."""
    _validate_length(blur_len, REGIME_C_LENGTH_RANGE)
    psf = make_pwm_psf(float(blur_len), angle_deg, periods=int(periods), duty=float(duty),
                       phase=float(phase), nonuniform=bool(nonuniform), seed=int(seed), regime="C")
    lin = _apply_hdr_psf(img, psf, hdr_gain=hdr_gain)
    out = linear_to_srgb(lin)
    kp_out = _shift_keypoints(_as_kpts(kpts), psf)
    meta: Dict[str, Any] = {
        "regime": "C",
        "kind": "pwm_stroboscopic",
        "blur_len_px": float(blur_len),
        "angle_deg": float(angle_deg),
        "periods": int(periods),
        "duty": float(duty),
        "phase": float(phase),
        "psf": psf,
        "psf_centroid_px": list(psf["centroid_px"]),
        "kpt_shift_px": list(psf["centroid_px"]),
        "hdr_gain": None if hdr_gain is None else float(hdr_gain),
    }
    return out, kp_out, meta


def apply_violent_blur(
    img: np.ndarray,
    kpts: Optional[np.ndarray],
    regime: str = "B",
    blur_len: float = 24.0,
    angle_deg: float = 0.0,
    seed: int = 0,
    **kwargs: Any,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Unified wrapper for regimes 'A' (foreground spin), 'B' (global), 'C' (PWM)."""
    r = str(regime).upper()
    if r == "A":
        return foreground_spin_blur(img, kpts, blur_len=blur_len, angle_deg=angle_deg, seed=seed, **kwargs)
    if r == "B":
        return global_motion_blur(img, kpts, blur_len=blur_len, angle_deg=angle_deg, seed=seed, **kwargs)
    if r == "C":
        return stroboscopic_motion_blur(img, kpts, blur_len=blur_len, angle_deg=angle_deg, seed=seed, **kwargs)
    raise ValueError(f"未知模糊体制: {regime}（支持 A / B / C）")


# ---------------------------------------------------------------------------
# Physical readability auto-degradation
# ---------------------------------------------------------------------------

def blur_readability_label(
    blur_len_px: float,
    apparent_w_px: float,
    blur_ratio_threshold: float = READABILITY_BLUR_RATIO,
    near_large_width_px: float = NEAR_LARGE_BOX_WIDTH_PX,
) -> int:
    """Return Stage 2 readability label (1=readable, 0=unreadable) from blur physics.

    Rule: a normal/tiny armor becomes unreadable when ``blur_len_px > 0.42 * apparent_w_px``.
    Near-distance large boxes (``apparent_w_px >= near_large_width_px``, default 100 px)
    are exempt from automatic rejection (their larger glyph pitch tolerates the blur), so
    the threshold only rejects genuinely smeared small/far targets.
    """
    w = float(apparent_w_px)
    b = float(blur_len_px)
    if not np.isfinite(w) or not np.isfinite(b):
        return 0
    if w <= 0.0 or b < 0.0:
        return 0
    if w >= float(near_large_width_px):
        return 1
    return 0 if b > float(blur_ratio_threshold) * w else 1


def readability_from_blur(
    blur_len_px: float,
    apparent_w_px: float,
    blur_ratio_threshold: float = READABILITY_BLUR_RATIO,
    near_large_width_px: float = NEAR_LARGE_BOX_WIDTH_PX,
) -> int:
    """Alias of :func:`blur_readability_label` for readability in pipeline code."""
    return blur_readability_label(blur_len_px, apparent_w_px, blur_ratio_threshold, near_large_width_px)


__all__ = [
    "REGIME_A_LENGTH_RANGE",
    "REGIME_B_LENGTH_RANGE",
    "REGIME_C_LENGTH_RANGE",
    "REGIME_A_MAX_TILT_DEG",
    "PWM_PERIODS_RANGE",
    "HDR_GAIN_RANGE",
    "READABILITY_BLUR_RATIO",
    "NEAR_LARGE_BOX_WIDTH_PX",
    "psf_centroid",
    "make_linear_psf",
    "make_curved_psf",
    "make_pwm_psf",
    "hdr_boost_linear",
    "apply_psf_linear",
    "make_foreground_mask",
    "foreground_spin_blur",
    "global_motion_blur",
    "stroboscopic_motion_blur",
    "apply_violent_blur",
    "blur_readability_label",
    "readability_from_blur",
]
