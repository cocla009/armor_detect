# -*- coding: utf-8 -*-
"""Physical optical / cross-focal augmentation library (image + keypoints in sync).

Conventions
-----------
- Images are OpenCV ``uint8`` BGR arrays ``[H, W, 3]``.
- Keypoints are ``float`` arrays ``[4, 2]`` in pixel coordinates:
  P0=TL, P1=TR, P2=BR, P3=BL (clockwise in image coordinates, y down).
- Any illumination degradation (exposure, halo bloom, motion blur, PWM scan bands)
  is executed in **linear light**: ``srgb -> I^2.2 -> degradation -> clip -> ^(1/2.2)``.
- Stage 1 red lines: in-plane rotation limited to +-25 deg, NO 90/180 deg rotation and
  NO vertical flip; horizontal flip must permute keypoints with ``[1, 0, 3, 2]``.
- Stage 2 red lines: NO horizontal/vertical flip, NO 90/180 deg rotation; hue jitter
  strictly bounded to +-0.02 (fraction of the hue circle).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from armor_vision.labels import KPT_FLIP_IDX

GAMMA_SRGB = 2.2
MIN_ROTATION_LIMIT_DEG = 25.0
SCALE_TARGET_WIDTH_RANGE = (12.0, 50.0)
BARREL_K1_RANGE = (-0.30, -0.05)
MOTION_KERNEL_LENGTH_RANGE = (3, 18)
PWM_ALPHA_RANGE = (0.15, 0.60)
STAGE2_HSV_H_MAX = 0.02


# ---------------------------------------------------------------------------
# Color-space helpers (linear light)
# ---------------------------------------------------------------------------

def srgb_to_linear(img: np.ndarray, gamma: float = GAMMA_SRGB) -> np.ndarray:
    """Convert uint8/float sRGB [0,255] image to float32 linear light [0,1] via I^gamma."""
    arr = img.astype(np.float32)
    if img.dtype == np.uint8 or float(arr.max()) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return np.power(arr, float(gamma), dtype=np.float32)


def linear_to_srgb(lin: np.ndarray, gamma: float = GAMMA_SRGB) -> np.ndarray:
    """Inverse of srgb_to_linear: clip linear light to [0,1], restore gamma, uint8."""
    clipped = np.clip(lin, 0.0, 1.0)
    out = np.power(clipped, 1.0 / float(gamma), dtype=np.float32) * 255.0
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _copy_kpts(kpts: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if kpts is None:
        return None
    arr = np.asarray(kpts, dtype=np.float64).reshape(4, 2).copy()
    return arr


def _as_kpts(kpts: np.ndarray) -> np.ndarray:
    arr = np.asarray(kpts, dtype=np.float64)
    if arr.shape != (4, 2):
        raise ValueError(f"keypoints 必须为 [4,2]，收到 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("keypoints 含非有限值")
    return arr.copy()


# ---------------------------------------------------------------------------
# Geometry transforms (keypoints always synchronized)
# ---------------------------------------------------------------------------

def flip_horizontal(img: np.ndarray, kpts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Horizontal mirror with mandatory keypoint permutation [1, 0, 3, 2].

    new_kpts[i] = mirror(old_kpts[perm[i]]), mirror x' = (W - 1) - x.
    """
    kp = _as_kpts(kpts)
    H, W = img.shape[:2]
    out = np.ascontiguousarray(img[:, ::-1])
    perm = list(KPT_FLIP_IDX)
    new_kp = kp[perm].copy()
    new_kp[:, 0] = float(W - 1) - new_kp[:, 0]
    return out, new_kp


def rotate_small_angle(
    img: np.ndarray,
    kpts: Optional[np.ndarray],
    angle_deg: float,
    center: Optional[Tuple[float, float]] = None,
    max_abs_deg: float = MIN_ROTATION_LIMIT_DEG,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """In-plane rotation limited to +-25 deg (prohibits 90/180/270 rotation)."""
    angle = float(angle_deg)
    limit = min(float(max_abs_deg), MIN_ROTATION_LIMIT_DEG)
    if abs(angle) > limit + 1e-9:
        raise ValueError(f"面内旋转限制在 +-{limit} deg（严禁 90/180 度旋转），收到 {angle}")
    H, W = img.shape[:2]
    if center is None:
        center = ((W - 1) / 2.0, (H - 1) / 2.0)
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, 1.0)
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    kp_out = None
    if kpts is not None:
        kp = _as_kpts(kpts)
        kp_out = kp @ M[:, :2].T + M[:, 2]
    return out, kp_out


def scale_image_and_kpts(
    img: np.ndarray,
    kpts: Optional[np.ndarray],
    scale: Optional[float] = None,
    out_size: Optional[Tuple[int, int]] = None,
    interpolation: int = cv2.INTER_AREA,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, float]]:
    """Resize image with OpenCV and map keypoints using exact pixel-center mapping.

    Pixel-center convention: x' = (x + 0.5) * sx - 0.5 (consistent with cv2.resize).
    """
    H, W = img.shape[:2]
    if out_size is not None:
        new_w, new_h = int(out_size[0]), int(out_size[1])
    else:
        if scale is None or scale <= 0:
            raise ValueError("必须提供正数 scale 或 out_size")
        new_w = max(1, int(round(W * float(scale))))
        new_h = max(1, int(round(H * float(scale))))
    new_w = max(1, new_w)
    new_h = max(1, new_h)
    interp = interpolation
    if new_w >= W and new_h >= H and interp == cv2.INTER_AREA:
        interp = cv2.INTER_LINEAR
    out = cv2.resize(img, (new_w, new_h), interpolation=interp)
    sx = new_w / float(W)
    sy = new_h / float(H)
    kp_out = None
    if kpts is not None:
        kp = _as_kpts(kpts)
        kp[:, 0] = (kp[:, 0] + 0.5) * sx - 0.5
        kp[:, 1] = (kp[:, 1] + 0.5) * sy - 0.5
        kp_out = kp
    return out, kp_out, {"sx": sx, "sy": sy, "scale": float((sx + sy) / 2.0)}


def _distortion_center_and_radius(
    H: int, W: int,
    center: Optional[Tuple[float, float]],
    norm_radius: Optional[float],
) -> Tuple[Tuple[float, float], float]:
    if center is None:
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    else:
        cx, cy = float(center[0]), float(center[1])
    if norm_radius is None:
        # max distance from center to image corners -> source coordinates have r_u <= 1
        rx = max(abs(0.0 - cx), abs((W - 1) - cx))
        ry = max(abs(0.0 - cy), abs((H - 1) - cy))
        norm_radius = math.hypot(rx, ry)
    if norm_radius <= 1e-6:
        raise ValueError("norm_radius 必须 > 0")
    return (cx, cy), float(norm_radius)


def barrel_distort_points(
    kpts: np.ndarray,
    k1: float,
    center: Tuple[float, float],
    norm_radius: float,
) -> np.ndarray:
    """Forward radial barrel distortion: p_d = c + (p_u - c) * (1 + k1 * r_u^2)."""
    kp = _as_kpts(kpts)
    c = np.asarray(center, dtype=np.float64)
    d = kp - c
    r_u = np.linalg.norm(d, axis=1) / float(norm_radius)
    factor = 1.0 + float(k1) * (r_u ** 2)
    return c + d * factor[:, None]


def _invert_barrel_radius(r_d: np.ndarray, k1: float, iters: int = 8) -> np.ndarray:
    """Invert r_d = r_u * (1 + k1 * r_u^2) by Newton iterations (k1 in [-0.30,-0.05])."""
    r_u = np.maximum(r_d, 0.0).astype(np.float32).copy()
    for _ in range(iters):
        f = r_u * (1.0 + k1 * r_u * r_u) - r_d
        fp = 1.0 + 3.0 * k1 * r_u * r_u
        fp = np.where(np.abs(fp) < 1e-4, 1e-4, fp)
        step = f / fp
        r_u = np.maximum(0.0, r_u - step)
    return r_u


def apply_barrel_distortion(
    img: np.ndarray,
    kpts: Optional[np.ndarray],
    k1: float,
    center: Optional[Tuple[float, float]] = None,
    norm_radius: Optional[float] = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Synthetic radial barrel distortion (k1 in [-0.30, -0.05]) with exact point sync."""
    k1 = float(k1)
    if not (BARREL_K1_RANGE[0] - 1e-9 <= k1 <= BARREL_K1_RANGE[1] + 1e-9):
        raise ValueError(f"k1 必须在 {BARREL_K1_RANGE} 内（桶形畸变），收到 {k1}")
    H, W = img.shape[:2]
    c, R = _distortion_center_and_radius(H, W, center, norm_radius)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = xs - c[0]
    dy = ys - c[1]
    r_d = np.hypot(dx, dy) / float(R)
    r_u = _invert_barrel_radius(r_d, k1)
    ratio = np.where(r_d > 1e-8, r_u / np.maximum(r_d, 1e-8), 1.0)
    map_x = (c[0] + dx * ratio).astype(np.float32)
    map_y = (c[1] + dy * ratio).astype(np.float32)
    out = cv2.remap(img, map_x, map_y, interpolation, borderMode=cv2.BORDER_REPLICATE)
    kp_out = None
    if kpts is not None:
        kp_out = barrel_distort_points(kpts, k1, c, R)
    meta = {"k1": k1, "center": [float(c[0]), float(c[1])], "norm_radius": float(R),
            "model": "r_d = r_u * (1 + k1 * r_u^2), normalized r"}
    return out, kp_out, meta


def simulate_6mm_view(
    img: np.ndarray,
    kpts: np.ndarray,
    target_width_px: float,
    k1: float = -0.15,
    center: Optional[Tuple[float, float]] = None,
    norm_radius: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Cross-focal simulation (15/24mm -> 6mm): downscale target to 12-50 px + barrel distortion.

    Keypoints are transformed exactly in sync: resize pixel-center mapping followed by
    the exact forward radial distortion model used to remap the image.
    """
    kp = _as_kpts(kpts)
    tw = float(target_width_px)
    if not (SCALE_TARGET_WIDTH_RANGE[0] - 1e-9 <= tw <= SCALE_TARGET_WIDTH_RANGE[1] + 1e-9):
        raise ValueError(f"target_width_px 必须在 {SCALE_TARGET_WIDTH_RANGE} px 内，收到 {tw}")
    w_top = float(np.linalg.norm(kp[1] - kp[0]))
    w_bot = float(np.linalg.norm(kp[2] - kp[3]))
    cur_w = max(1e-6, 0.5 * (w_top + w_bot))
    scale = tw / cur_w
    img_s, kp_s, meta_s = scale_image_and_kpts(img, kp, scale=scale)
    img_d, kp_d, meta_d = apply_barrel_distortion(img_s, kp_s, k1=k1, center=center, norm_radius=norm_radius)
    assert kp_d is not None
    meta: Dict[str, Any] = {
        "target_width_px": tw,
        "scale": meta_s["scale"],
        "k1": float(k1),
        "barrel_center": meta_d["center"],
        "barrel_norm_radius": meta_d["norm_radius"],
    }
    return img_d, kp_d, meta


# ---------------------------------------------------------------------------
# Photometric optical degradations (all in linear light)
# ---------------------------------------------------------------------------

def apply_low_exposure(
    img: np.ndarray,
    kpts: Optional[np.ndarray] = None,
    gamma: float = 2.2,
    gain: float = 0.55,
    erode_iters: int = 1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Low-exposure discrete-LED regime: gamma > 1.8 + mild highlight erosion, linear light."""
    gamma = float(gamma)
    if gamma <= 1.8:
        raise ValueError(f"低曝光 Discrete-LED 体制 gamma 必须 > 1.8，收到 {gamma}")
    if not (0.05 <= float(gain) <= 1.5):
        raise ValueError("gain 超出合理范围 [0.05, 1.5]")
    lin = srgb_to_linear(img)
    lum = lin.mean(axis=2)
    bright = (lum > 0.25).astype(np.uint8)
    if erode_iters and int(erode_iters) > 0 and bool(bright.any()):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        eroded = cv2.erode(bright, kernel, iterations=int(erode_iters))
        ring = (bright > 0) & (eroded == 0)
        lin[ring] *= 0.35
    lin = np.clip(lin * float(gain), 0.0, 1.0)
    # In linear space: (x^2.2)^gamma -> restore ^(1/2.2) yields display-space x^gamma
    lin = np.clip(np.power(lin, gamma, dtype=np.float32), 0.0, 1.0)
    out = linear_to_srgb(lin)
    return out, _copy_kpts(kpts)


def apply_overexposure_halo(
    img: np.ndarray,
    kpts: Optional[np.ndarray] = None,
    gain: float = 2.6,
    bloom_sigma: float = 3.0,
    bloom_strength: float = 0.65,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Close-range over-exposure: high gain clipping to 255 + Gaussian halo bloom, linear light.

    Bloom is computed per RGB channel independently from the clipped linear image so
    saturated white cores keep the colored peripheral halo.
    """
    if not (1.2 <= float(gain) <= 8.0):
        raise ValueError("gain 超出合理范围 [1.2, 8.0]")
    if float(bloom_sigma) <= 0 or float(bloom_sigma) > 15:
        raise ValueError("bloom_sigma 超出合理范围 (0, 15]")
    lin = srgb_to_linear(img)
    lin_sat = np.clip(lin * float(gain), 0.0, 1.0)
    bloom = cv2.GaussianBlur(lin_sat, (0, 0), sigmaX=float(bloom_sigma), sigmaY=float(bloom_sigma))
    out_lin = np.clip(lin_sat + float(bloom_strength) * bloom, 0.0, 1.0)
    out = linear_to_srgb(out_lin)
    return out, _copy_kpts(kpts)


def make_motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Create a normalized 1D directional motion-blur kernel (length 3-18 px)."""
    L = int(round(float(length)))
    if not (MOTION_KERNEL_LENGTH_RANGE[0] <= L <= MOTION_KERNEL_LENGTH_RANGE[1]):
        raise ValueError(f"运动模糊核长必须在 {MOTION_KERNEL_LENGTH_RANGE} px 内，收到 {length}")
    ksize = L if L % 2 == 1 else L + 1
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    c = ksize // 2
    ang = math.radians(float(angle_deg))
    half = (L - 1) / 2.0
    dx = math.cos(ang) * half
    dy = math.sin(ang) * half
    p0 = (int(round(c - dx)), int(round(c - dy)))
    p1 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(kernel, p0, p1, 1.0, thickness=1, lineType=cv2.LINE_AA)
    s = float(kernel.sum())
    if s <= 1e-8:
        kernel[ksize // 2, ksize // 2] = 1.0
    else:
        kernel /= s
    return kernel


def apply_motion_blur(
    img: np.ndarray,
    kpts: Optional[np.ndarray] = None,
    length: int = 9,
    angle_deg: float = 0.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Directional 1D motion blur applied in linear light (kernel length 3-18 px)."""
    kernel = make_motion_blur_kernel(length, angle_deg)
    lin = srgb_to_linear(img)
    blurred = cv2.filter2D(lin, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    out = linear_to_srgb(np.clip(blurred, 0.0, 1.0))
    return out, _copy_kpts(kpts)


def apply_pwm_scan_bands(
    img: np.ndarray,
    kpts: Optional[np.ndarray] = None,
    num_bands: Optional[int] = None,
    alpha_range: Tuple[float, float] = PWM_ALPHA_RANGE,
    dropout_prob: float = 0.25,
    seed: int = 0,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """PWM/TDM horizontal scan dark-band artifact in linear light.

    Random horizontal row bands inside the armor region (keypoint bbox) are attenuated
    by 15%-60% (multiplicative factor 1-alpha in linear light) or locally dropped.
    """
    a_lo, a_hi = float(alpha_range[0]), float(alpha_range[1])
    if not (0.0 < a_lo <= a_hi <= 1.0):
        raise ValueError("alpha_range 必须满足 0 < lo <= hi <= 1")
    if not (0.0 <= float(dropout_prob) <= 1.0):
        raise ValueError("dropout_prob 必须在 [0,1]")
    rng = np.random.default_rng(int(seed))
    H, W = img.shape[:2]
    if kpts is not None:
        kp = _as_kpts(kpts)
        x0 = int(max(0, math.floor(float(kp[:, 0].min()))))
        x1 = int(min(W - 1, math.ceil(float(kp[:, 0].max()))))
        y0 = int(max(0, math.floor(float(kp[:, 1].min()))))
        y1 = int(min(H - 1, math.ceil(float(kp[:, 1].max()))))
    else:
        x0, x1, y0, y1 = 0, W - 1, 0, H - 1
    region_h = max(1, y1 - y0 + 1)
    if num_bands is None:
        n_bands = int(rng.integers(2, 6)) if region_h >= 4 else 1
    else:
        n_bands = max(1, int(num_bands))
    lin = srgb_to_linear(img)
    bands_meta = []
    # Make sure attenuation/dropout always hits the armor-region width
    for _ in range(n_bands):
        thickness = int(rng.integers(1, max(2, min(5, region_h + 1))))
        thickness = min(thickness, region_h)
        ys = int(rng.integers(y0, max(y0 + 1, y1 - thickness + 2)))
        ye = min(y1 + 1, ys + thickness)
        if rng.random() < float(dropout_prob):
            factor = 0.0
            kind = "dropout"
        else:
            alpha = float(rng.uniform(a_lo, a_hi))
            factor = 1.0 - alpha
            kind = "attenuate"
        lin[ys:ye, x0:x1 + 1, :] *= float(factor)
        bands_meta.append({"y0": ys, "y1": ye, "x0": x0, "x1": x1,
                           "kind": kind, "linear_factor": round(float(factor), 4),
                           "alpha": round(1.0 - float(factor), 4)})
    out = linear_to_srgb(np.clip(lin, 0.0, 1.0))
    return out, _copy_kpts(kpts), {"bands": bands_meta, "seed": int(seed)}


# ---------------------------------------------------------------------------
# Stage 1 / Stage 2 composite augmentation entry points
# ---------------------------------------------------------------------------

def augment_stage1(
    img: np.ndarray,
    kpts: np.ndarray,
    seed: int = 0,
    degrees: float = 20.0,
    fliplr_prob: float = 0.5,
    cross_focal_prob: float = 0.25,
    exposure_prob: float = 0.4,
    motion_blur_prob: float = 0.35,
    pwm_prob: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Stage 1 safe augmentation pipeline (image + keypoints in sync).

    Enforces: rotation in +-min(degrees,25), no 90/180 rotations, no vertical flip;
    horizontal flip permutes keypoints [1,0,3,2]; all photometric steps in linear light.
    """
    rng = np.random.default_rng(int(seed))
    if abs(float(degrees)) > MIN_ROTATION_LIMIT_DEG + 1e-9:
        raise ValueError(f"Stage 1 degrees 不得超过 +-{MIN_ROTATION_LIMIT_DEG}")
    out = img.copy()
    kp = _as_kpts(kpts)
    meta: Dict[str, Any] = {}
    # 1) small in-plane rotation around the armor centroid (keeps target in frame)
    if degrees > 0 and rng.random() < 0.8:
        angle = float(rng.uniform(-degrees, degrees))
        center = (float(kp[:, 0].mean()), float(kp[:, 1].mean()))
        out, kp2 = rotate_small_angle(out, kp, angle, center=center)
        assert kp2 is not None
        kp = kp2
        meta["rotation_deg"] = round(angle, 3)
    # 2) horizontal flip with mandatory keypoint permutation [1, 0, 3, 2]
    if rng.random() < float(fliplr_prob):
        out, kp = flip_horizontal(out, kp)
        meta["fliplr"] = True
        meta["kpt_flip_perm"] = list(KPT_FLIP_IDX)
    # 3) cross-focal (15/24mm -> 6mm) downscale + barrel distortion
    if rng.random() < float(cross_focal_prob):
        target_w = float(rng.uniform(*SCALE_TARGET_WIDTH_RANGE))
        k1 = float(rng.uniform(*BARREL_K1_RANGE))
        out, kp, cf_meta = simulate_6mm_view(out, kp, target_w, k1)
        meta["cross_focal"] = cf_meta
    # 4) dual-regime exposure in linear light
    if rng.random() < float(exposure_prob):
        if rng.random() < 0.5:
            gamma = float(rng.uniform(1.9, 2.6))
            gain = float(rng.uniform(0.35, 0.75))
            out, kp_x = apply_low_exposure(out, kp, gamma=gamma, gain=gain)
            meta["exposure"] = {"regime": "low", "gamma": round(gamma, 3), "gain": round(gain, 3)}
        else:
            gain = float(rng.uniform(2.0, 4.0))
            sigma = float(rng.uniform(1.5, 4.5))
            out, kp_x = apply_overexposure_halo(out, kp, gain=gain, bloom_sigma=sigma)
            meta["exposure"] = {"regime": "overexposed", "gain": round(gain, 3), "bloom_sigma": round(sigma, 3)}
        if kp_x is not None:
            kp = kp_x
    # 5) directional motion blur
    if rng.random() < float(motion_blur_prob):
        length = int(rng.integers(3, 10))
        angle = float(rng.uniform(0.0, 180.0))
        out, kp_x = apply_motion_blur(out, kp, length=length, angle_deg=angle)
        meta["motion_blur"] = {"length": length, "angle_deg": round(angle, 2)}
        if kp_x is not None:
            kp = kp_x
    # 6) PWM/TDM scan bands inside armor region
    if rng.random() < float(pwm_prob):
        out, kp_x, pwm_meta = apply_pwm_scan_bands(out, kp, seed=seed + 17)
        meta["pwm_bands"] = pwm_meta["bands"]
        if kp_x is not None:
            kp = kp_x
    return out, kp, meta


def augment_stage2_roi(
    roi: np.ndarray,
    seed: int = 0,
    hsv_h: float = 0.015,
    exposure_prob: float = 0.35,
    motion_blur_prob: float = 0.25,
    pwm_prob: float = 0.30,
) -> np.ndarray:
    """Stage 2 ROI augmentation. Forbids flips (H/V) and 90/180 rotations; hue jitter <= +-0.02."""
    if abs(float(hsv_h)) > STAGE2_HSV_H_MAX + 1e-12:
        raise ValueError(f"Stage 2 HSV 色相抖动严格限制在 +-{STAGE2_HSV_H_MAX}，收到 {hsv_h}")
    if roi.ndim != 3 or roi.shape[2] != 3:
        raise ValueError("roi 必须为 [H,W,3] BGR 图像")
    rng = np.random.default_rng(int(seed))
    out = roi.copy()
    # Narrow-band hue jitter only (no flips / no rotations ever in Stage 2)
    if abs(hsv_h) > 0:
        delta = float(rng.uniform(-abs(hsv_h), abs(hsv_h))) * 180.0  # OpenCV H in [0,179]
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = np.mod(hsv[:, :, 0] + delta, 180.0)
        out = cv2.cvtColor(np.clip(np.rint(hsv), 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < float(exposure_prob):
        if rng.random() < 0.5:
            out, _ = apply_low_exposure(out, gamma=float(rng.uniform(1.9, 2.5)), gain=float(rng.uniform(0.45, 0.8)))
        else:
            out, _ = apply_overexposure_halo(out, gain=float(rng.uniform(2.0, 3.5)),
                                             bloom_sigma=float(rng.uniform(1.0, 3.0)))
    if rng.random() < float(motion_blur_prob):
        out, _ = apply_motion_blur(out, length=int(rng.integers(3, 8)), angle_deg=float(rng.uniform(0, 180)))
    if rng.random() < float(pwm_prob):
        out, _, _ = apply_pwm_scan_bands(out, kpts=None, seed=seed + 31, dropout_prob=0.15)
    return out
