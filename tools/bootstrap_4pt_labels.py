#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RoboMaster 新款点阵屏幕装甲板 —— 离线 RANSAC 虚拟直线中心脊交点预标与质检工具
==============================================================================

流程概览：
  模块 A 双机制光学分割与多实例候选提取
      - 按 manifest 的帧级颜色弱标签 (red/blue) 选择主通道；
      - 使用外围光晕色差 (红: R-G & R-B；蓝: B-R & B-G) 分割发光区域，
        自动排除黄/白血条灯带（其外围无红/蓝彩晕，且脊点采样受光晕支撑掩膜约束）；
      - 使用按视频的静态背景光晕掩膜（从该视频多帧交集中估计）抑制塑料筐/桶等
        静止彩色背景干扰；
      - 支持单帧 1..N 块装甲板多实例候选（不硬编码 top-1）。

  模块 B 四条直线 RANSAC + Huber-IRLS 拟合与虚拟交点求解
      - 禁止使用 minAreaRect / approxPolyDP 顶点作为最终四点（仅用 minAreaRect
        初始化候选粗略矩形以确定采样带）；
      - 对 top/bottom/left/right 四边中段 60% 取窄带，使用主通道 (R 或 B) 沿法向
        提取脊线点（沿切向 1D 高斯平滑 + 半高宽加权质心，避免黄白芯“凹坑”与灯珠间隙）；
      - 每边独立 RANSAC + 加权 Huber-IRLS 正交直线拟合；
      - 虚拟交点 P0(TL)=top∩left, P1(TR)=top∩right, P2(BR)=bottom∩right,
        P3(BL)=bottom∩left；
      - 严格几何校验：顺时针凸四边形（4 角归一化叉积 sin > 0.15）、
        (P3-P0) 向下且与 (0,+1) 夹角 <= 45°、(P1-P0) 向右 (dx > 0)。

  模块 C 三级标签输出
      - silver / review / ignore，绝不对失败帧静默输出空背景负样本；
      - labels_silver_stage1/ (YOLO-Pose 4 点，仅 silver 帧)；
      - gold_review/ (LabelMe JSON + 3x 放大裁剪叠加图，覆盖全部 Gold 候选帧)。

  模块 D 质检拼图与统计报告
      - bootstrap_report.json / bootstrap_report.md；
      - qa_silver_grid.jpg (4x4)、qa_review_grid.jpg (4x4)、qa_dual_plate_grid.jpg (2x4)。

用法示例：
    .venv/bin/python tools/bootstrap_4pt_labels.py --keyframes-dir keyframes \
        --out-dir bootstrap_labels --only-gold --workers 8 --seed 42
    .venv/bin/python tools/bootstrap_4pt_labels.py --keyframes-dir keyframes \
        --out-dir bootstrap_labels --limit 120 --workers 8 --seed 42
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import textwrap
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

TOOL_VERSION = "1.0.0"

SETUP_ORDER: Tuple[str, ...] = ("f15_d5m_flat", "f24_d2m_top", "f24_d3m_flat")
COLOR_ORDER: Tuple[str, ...] = ("red", "blue")
DIGIT_ORDER: Tuple[int, ...] = (1, 3, 4, 7)
ALL_BUCKETS: Tuple[Tuple[str, str, int], ...] = tuple(
    (s, c, d) for s in SETUP_ORDER for c in COLOR_ORDER for d in DIGIT_ORDER
)
EDGE_NAMES: Tuple[str, ...] = ("top", "bottom", "left", "right")

# ------------------------- 颜色 / 脊线 / 拟合超参数 -------------------------
HALO_METRIC_VERSION = "halo_rgb_v1"
HALO_RED_MIN_RG = 40
HALO_RED_MIN_RB = 40
HALO_RED_MIN_R = 90
HALO_BLUE_MIN_BR = 30
HALO_BLUE_MIN_BG = 15
HALO_BLUE_MIN_B = 80

STATIC_MASK_FRAMES = 8          # 每个视频用于估计静态背景的采样帧数
STATIC_MASK_THRESHOLD = 0.70    # 光晕出现频率 >= 该阈值视为静态背景
STATIC_MASK_CLOSE_K = 5
STATIC_MASK_DILATE_K = 7

CAND_MIN_AREA = 400             # 候选实例最小光晕面积 (px)
CAND_MIN_SIDE = 14              # 候选实例 bbox 最小边长 (px)
MAX_INSTANCES = 5               # 单帧最多处理实例数
# 按机位配置的候选最小 bbox 最大边（px）：过滤舵机小 LED、背景蓝圆点等非装甲小光斑，
# 同时保留极端侧视的窄长装甲板（5m 约 24x47+，2m/3m 侧板高度 100+）。
SETUP_MIN_CANDIDATE_MAX_DIM: Dict[str, float] = {
    "f15_d5m_flat": 34.0,
    "f24_d2m_top": 90.0,
    "f24_d3m_flat": 80.0,
}

EDGE_U_FRAC = 0.60              # 仅采样每条边中段 60%（显式避开 45° 斜切角与顶部干扰）
RIDGE_ABS_MIN = 100.0           # 主通道脊线峰值绝对阈值
RIDGE_PROM_MIN = 20.0           # 脊线峰值 prominence 阈值
RIDGE_SUPPORT_DILATE_K = 7      # 光晕支撑掩膜膨胀核（保证白黄芯灯珠不产生凹坑）

RANSAC_ITERS = 120
RANSAC_DIR_COS_MIN = math.cos(math.radians(40.0))
IRLS_HUBER_DELTA = 1.0
IRLS_ITERS = 15

MIN_CORNER_SIN = 0.15           # 4 个拐角归一化叉积 (> 0.15)
ANTI_FLIP_LEFT_COS = math.cos(math.radians(45.0))
MIN_ASPECT_WH = 0.55            # w/h < 0.55 视为极端侧视 -> review
MAX_OPPOSITE_EDGE_ANGLE_DEG = 10.0   # 上下/左右对边夹角 > 10° 视为误抓内部笔画或严重畸变 -> review
MIN_OPPOSITE_EDGE_RATIO = 0.78       # 上下/左右对边长度比 < 0.78 视为异常截短梯形 -> review
SILVER_RMSE_ABS = 1.5
SILVER_RMSE_REL_W = 0.025
SILVER_GLOW_FRACTION_MIN = 0.02
SILVER_GLOW_P95_MIN = 110.0
UNLABELED_SALIENT_MIN_PX = 200  # 未被有效四点解释的显著光晕连通域最小面积

# 无静态掩膜时的后备候选过滤（静态掩膜不可用才启用）
FALLBACK_GP90_MIN = 120.0
FALLBACK_INNER_LSTD_MIN = 12.0
FALLBACK_INNER_DARK = 0.06
FALLBACK_INNER_BRIGHT = 0.06
FALLBACK_INNER_LSTD_HI = 18.0

YOLO_CLASS_ID = {"red": 0, "blue": 1}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def stable_seed(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def natural_key(text: str) -> Tuple[Tuple[int, Any], ...]:
    out: List[Tuple[int, Any]] = []
    for p in re.split(r"(\d+)", str(text)):
        if p == "":
            continue
        out.append((0, int(p)) if p.isdigit() else (1, p.lower()))
    return tuple(out)


def bucket_key_str(bucket: Tuple[str, str, int]) -> str:
    return f"{bucket[0]}|{bucket[1]}|d{bucket[2]}"


def record_sort_key(rec: Dict[str, Any]) -> Tuple[Any, ...]:
    setup_idx = {s: i for i, s in enumerate(SETUP_ORDER)}
    color_idx = {c: i for i, c in enumerate(COLOR_ORDER)}
    digit_idx = {d: i for i, d in enumerate(DIGIT_ORDER)}
    return (
        setup_idx.get(str(rec.get("setup")), 99),
        color_idx.get(str(rec.get("color")), 99),
        digit_idx.get(int(rec.get("digit", 0)), 99),
        natural_key(str(rec.get("video_id", rec.get("video_key", "")))),
        int(rec.get("frame_idx", 0)),
    )


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _r(x: Optional[float], nd: int = 4) -> Optional[float]:
    if x is None:
        return None
    v = float(x)
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _safe_mean(vals: Sequence[float]) -> Optional[float]:
    return float(np.mean(vals)) if len(vals) > 0 else None


# ---------------------------------------------------------------------------
# 模块 A：光晕分割与特征辅助
# ---------------------------------------------------------------------------

def compute_halo_and_primary(bgr: np.ndarray, color: str) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (halo 布尔掩膜, 主通道 uint8 连续数组)。

    颜色分离红线：仅用外围光晕色差锁定发光区域，不直接用 R - αG 找灯珠中心。
    """
    rgb = bgr[:, :, ::-1]
    R = rgb[:, :, 0].astype(np.int16)
    G = rgb[:, :, 1].astype(np.int16)
    B = rgb[:, :, 2].astype(np.int16)
    if color == "red":
        halo = ((R - G) >= HALO_RED_MIN_RG) & ((R - B) >= HALO_RED_MIN_RB) & (R >= HALO_RED_MIN_R)
        primary = np.ascontiguousarray(rgb[:, :, 0])
    else:
        halo = ((B - R) >= HALO_BLUE_MIN_BR) & ((B - G) >= HALO_BLUE_MIN_BG) & (B >= HALO_BLUE_MIN_B)
        primary = np.ascontiguousarray(rgb[:, :, 2])
    return halo, primary


def _fallback_comp_passes(bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
    """静态掩膜不可用时的后备过滤（避免把纯色塑料筐/桶当成装甲候选）。"""
    x, y, w, h = bbox
    H, W = bgr.shape[:2]
    x0 = max(0, x - 2)
    y0 = max(0, y - 2)
    x1 = min(W, x + w + 2)
    y1 = min(H, y + h + 2)
    crop = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    gp90 = float(np.percentile(grad, 90))
    lum = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ix0 = max(0, x + w // 4 - x0)
    iy0 = max(0, y + h // 4 - y0)
    ix1 = min(lum.shape[1], ix0 + w // 2)
    iy1 = min(lum.shape[0], iy0 + h // 2)
    inner = lum[iy0:iy1, ix0:ix1]
    if inner.size == 0:
        return False
    in_lstd = float(inner.std())
    in_dark = float((inner < 70).mean())
    in_bright = float((inner > 170).mean())
    if gp90 < FALLBACK_GP90_MIN:
        return False
    if in_lstd < FALLBACK_INNER_LSTD_MIN:
        return False
    if not (in_dark >= FALLBACK_INNER_DARK or in_bright >= FALLBACK_INNER_BRIGHT
            or in_lstd >= FALLBACK_INNER_LSTD_HI):
        return False
    return True


def _norm_rect_from_comp(comp_crop: np.ndarray, ox: int, oy: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """由候选连通域估计粗略定向矩形（仅用于初始化采样带，不作为最终四点）。"""
    cnts, _ = cv2.findContours(comp_crop.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise RuntimeError("empty component contour")
    c = max(cnts, key=cv2.contourArea)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    box = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float64)
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    e = max(edges, key=lambda v: abs(v[0]))
    norm = float(np.linalg.norm(e))
    if norm < 1e-6:
        raise RuntimeError("degenerate minAreaRect")
    ew = e / norm
    if ew[0] < 0:
        ew = -ew
    eh = np.array([-ew[1], ew[0]], dtype=np.float64)
    if eh[1] < 0:
        eh = -eh
    ctr = np.array([cx, cy], dtype=np.float64)
    us = [(p - ctr) @ ew for p in box]
    vs = [(p - ctr) @ eh for p in box]
    uc = (min(us) + max(us)) / 2.0
    vc = (min(vs) + max(vs)) / 2.0
    center = ctr + uc * ew + vc * eh
    center[0] += ox
    center[1] += oy
    w0 = float(max(us) - min(us))
    h0 = float(max(vs) - min(vs))
    return center, ew, eh, w0, h0


def extract_edge_ridge_points(
    primary: np.ndarray,
    support: np.ndarray,
    center: np.ndarray,
    ew: np.ndarray,
    eh: np.ndarray,
    w0: float,
    h0: float,
    edge_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """沿某条边的中段 60% 窄带，用主通道沿法向提取光度脊线点。

    步骤：
      1) 在 (u=切向, d=法向) 网格重采样主通道条带；光晕支撑掩膜外置零（排除黄/白血条）；
      2) 沿切向 1D 高斯平滑（桥接离散灯珠间隙）；
      3) 每列沿法向取峰值，检查峰值/显著度/带宽内部性；
      4) 在峰值半高宽窗口内做加权质心（亚像素，避免平顶或白黄芯“凹坑”偏移）。
    返回 (pts[N,2] 原图坐标, uvals[N], weights[N], n_columns)。
    """
    dim = min(w0, h0)
    d_out = min(0.06 * dim, 8.0)
    # 5m 模糊大光晕板的脊线可能位于 rough 边界内侧 ~15-18px，故内带宽放宽到 max(0.26*dim, 12)，
    # 同时上限 28px 仍小于 2m 板的数字点阵起始位置（~35px），避免采到内部数字笔画。
    d_in = min(max(0.26 * dim, 12.0), 28.0)
    if edge_idx == 0:    # top
        em = center - (h0 / 2.0) * eh
        tan, nin, L = ew, eh, w0
    elif edge_idx == 1:  # bottom
        em = center + (h0 / 2.0) * eh
        tan, nin, L = ew, -eh, w0
    elif edge_idx == 2:  # left
        em = center - (w0 / 2.0) * ew
        tan, nin, L = eh, ew, h0
    else:                # right
        em = center + (w0 / 2.0) * ew
        tan, nin, L = eh, -ew, h0

    us = np.arange(-EDGE_U_FRAC / 2.0 * L, EDGE_U_FRAC / 2.0 * L + 1e-6, 1.0, dtype=np.float64)
    ds = np.arange(-d_out, d_in + 1e-6, 0.5, dtype=np.float64)
    n_u = len(us)
    if n_u < 5 or len(ds) < 5 or L < 6.0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0), np.zeros(0), int(n_u)

    mx = (em[0] + us[None, :] * tan[0] + ds[:, None] * nin[0]).astype(np.float32)
    my = (em[1] + us[None, :] * tan[1] + ds[:, None] * nin[1]).astype(np.float32)
    strip = cv2.remap(primary, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    sup = cv2.remap(support, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    strip *= (sup > 0).astype(np.float32)
    sig_u = max(0.8, 0.015 * L)
    strip = cv2.GaussianBlur(strip, (0, 0), sigmaX=float(sig_u), sigmaY=0.6)

    n_s = strip.shape[0]
    col_idx = np.arange(n_u)
    peak_idx = strip.argmax(axis=0)
    peak_val = strip[peak_idx, col_idx]
    k20 = int(round(0.20 * (n_s - 1)))
    base_cols = np.partition(strip, k20, axis=0)[k20, :]
    prom_cols = peak_val - base_cols
    valid = (
        (peak_idx > 1) & (peak_idx < n_s - 2)
        & (peak_val >= RIDGE_ABS_MIN) & (prom_cols >= RIDGE_PROM_MIN)
        & (sup[peak_idx, col_idx] > 0)
    )
    pts: List[Tuple[float, float]] = []
    uvals: List[float] = []
    ws: List[float] = []
    for j in np.nonzero(valid)[0].tolist():
        pi = int(peak_idx[j])
        col = strip[:, j]
        base = float(base_cols[j])
        prom = float(prom_cols[j])
        half = base + 0.5 * prom
        lo, hi = pi, pi
        while lo > 0 and col[lo - 1] >= half:
            lo -= 1
        while hi < n_s - 1 and col[hi + 1] >= half:
            hi += 1
        lo2 = max(0, lo - 1)
        hi2 = min(n_s - 1, hi + 1)
        seg = np.maximum(col[lo2:hi2 + 1] - base, 0.0)
        ssum = float(seg.sum())
        if ssum <= 1e-6:
            continue
        d_ridge = float((ds[lo2:hi2 + 1] * seg).sum() / ssum)
        u = float(us[j])
        x = em[0] + u * tan[0] + d_ridge * nin[0]
        y = em[1] + u * tan[1] + d_ridge * nin[1]
        pts.append((x, y))
        uvals.append(u)
        ws.append(min(1.0, max(0.05, prom / 180.0)))
    if not pts:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0), np.zeros(0), int(n_u)
    return (
        np.asarray(pts, dtype=np.float64),
        np.asarray(uvals, dtype=np.float64),
        np.asarray(ws, dtype=np.float64),
        int(n_u),
    )


# ---------------------------------------------------------------------------
# 模块 B：RANSAC + Huber-IRLS 直线拟合与虚拟交点
# ---------------------------------------------------------------------------

def fit_line_ransac_irls(
    pts: np.ndarray,
    uvals: np.ndarray,
    ws: np.ndarray,
    L: float,
    expected_tangent: np.ndarray,
    expected_normal: np.ndarray,
    rng: np.random.Generator,
    n_columns: int,
    inlier_tau: float,
) -> Dict[str, Any]:
    """对单条边的脊线点做 RANSAC + 加权 Huber-IRLS 正交直线拟合。"""
    info: Dict[str, Any] = {
        "inliers": 0, "n_ridge_points": int(len(pts)), "n_columns": int(n_columns),
        "coverage": 0.0, "rmse_px": None, "angle_deg": None, "ok": False,
        "line": None, "min_inliers_required": int(max(5, int(round(0.20 * n_columns)))),
        "inlier_tau_px": round(float(inlier_tau), 4),
    }
    n = len(pts)
    if n < 4:
        return info
    best_inl: Optional[np.ndarray] = None
    best_score = -1.0
    min_pair_dist = max(3.0, 0.15 * L)
    for _ in range(RANSAC_ITERS):
        i, j = rng.choice(n, 2, replace=False)
        p1, p2 = pts[int(i)], pts[int(j)]
        d = p2 - p1
        norm = math.hypot(float(d[0]), float(d[1]))
        if norm < min_pair_dist:
            continue
        normal = np.array([-d[1], d[0]], dtype=np.float64) / norm
        if abs(float(normal @ expected_normal)) < RANSAC_DIR_COS_MIN:
            continue
        c = float(normal @ p1)
        resid = np.abs(pts @ normal - c)
        inl = resid <= inlier_tau
        cnt = int(inl.sum())
        if cnt < 4:
            continue
        score = float(cnt) + 0.01 * float(ws[inl].sum())
        if score > best_score:
            best_score = score
            best_inl = inl
    if best_inl is None:
        return info
    idx = np.nonzero(best_inl)[0]
    if len(idx) < 4:
        return info
    P = pts[idx].copy()
    W0 = np.maximum(ws[idx].copy(), 1e-3)
    W = W0.copy()
    normal = np.array([0.0, 1.0])
    c = 0.0
    for _ in range(IRLS_ITERS):
        wsum = float(W.sum())
        if wsum <= 0:
            break
        mean = (P * W[:, None]).sum(axis=0) / wsum
        Q = P - mean
        C = (Q * W[:, None]).T @ Q
        eigvals, eigvecs = np.linalg.eigh(C)
        normal = eigvecs[:, 0]
        c = float(normal @ mean)
        resid_p = P @ normal - c
        absr = np.abs(resid_p)
        huber = np.where(absr <= IRLS_HUBER_DELTA, 1.0, IRLS_HUBER_DELTA / np.maximum(absr, 1e-6))
        W_new = W0 * huber
        if np.allclose(W_new, W, atol=1e-6):
            W = W_new
            break
        W = W_new
    resid_all = np.abs(pts @ normal - c)
    inl = resid_all <= inlier_tau
    cnt = int(inl.sum())
    if cnt < 4:
        return info
    rmse = float(np.sqrt(np.mean((pts[inl] @ normal - c) ** 2)))
    u_in = uvals[inl]
    coverage = float((float(u_in.max()) - float(u_in.min())) / max(1e-6, EDGE_U_FRAC * L))
    dirv = np.array([-normal[1], normal[0]], dtype=np.float64)
    cos_ang = abs(float(dirv @ expected_tangent))
    angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, cos_ang)))))
    ok = bool(
        cnt >= info["min_inliers_required"]
        and coverage >= 0.35
        and angle_deg <= 40.0
        and math.isfinite(rmse)
    )
    info.update({
        "inliers": cnt,
        "coverage": round(coverage, 4),
        "rmse_px": round(rmse, 4),
        "angle_deg": round(angle_deg, 3),
        "ok": ok,
        "line": {"normal": [round(float(normal[0]), 8), round(float(normal[1]), 8)], "c": round(float(c), 6)},
    })
    return info


def intersect_lines(l1: Dict[str, Any], l2: Dict[str, Any]) -> Optional[np.ndarray]:
    if l1 is None or l2 is None:
        return None
    n1 = l1["normal"]
    n2 = l2["normal"]
    c1, c2 = float(l1["c"]), float(l2["c"])
    det = n1[0] * n2[1] - n1[1] * n2[0]
    if abs(det) < 0.05:
        return None
    x = (c1 * n2[1] - n1[1] * c2) / det
    y = (n1[0] * c2 - c1 * n2[0]) / det
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return np.array([x, y], dtype=np.float64)


def polygon_signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def check_quad_geometry(
    quad: Optional[np.ndarray],
    rough_w: float,
    rough_h: float,
    W: int,
    H: int,
) -> Dict[str, Any]:
    """严格几何与绕序硬校验（顺时针凸四边形 + 归一化叉积 > 0.15 + 防 90° 翻转）。"""
    out: Dict[str, Any] = {
        "finite": False, "convex_clockwise": False, "corner_sin": [None, None, None, None],
        "min_corner_sin": None, "signed_area": None,
        "anti_flip_ok": False, "left_down_cos": None, "left_angle_deg": None, "top_dx": None,
        "corners_in_image": False, "size_sane": False, "valid": False,
    }
    if quad is None:
        return out
    P = np.asarray(quad, dtype=np.float64)
    if P.shape != (4, 2) or not np.all(np.isfinite(P)):
        return out
    out["finite"] = True
    sins: List[float] = []
    for i in range(4):
        prev = P[(i - 1) % 4]
        cur = P[i]
        nxt = P[(i + 1) % 4]
        v1 = cur - prev
        v2 = nxt - cur
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            sins.append(0.0)
        else:
            cross = float(v1[0] * v2[1] - v1[1] * v2[0])
            sins.append(cross / (n1 * n2))
    area = polygon_signed_area(P)
    out["corner_sin"] = [round(s, 4) for s in sins]
    out["min_corner_sin"] = round(min(sins), 4)
    out["signed_area"] = round(float(area), 3)
    convex_ok = (min(sins) > MIN_CORNER_SIN) and (area > 0)
    out["convex_clockwise"] = bool(convex_ok)

    top_vec = P[1] - P[0]
    left_vec = P[3] - P[0]
    top_dx = float(top_vec[0])
    left_len = float(np.linalg.norm(left_vec))
    left_down_cos = float(left_vec[1] / left_len) if left_len > 1e-6 else None
    out["top_dx"] = round(top_dx, 4)
    out["left_down_cos"] = round(left_down_cos, 4) if left_down_cos is not None else None
    out["left_angle_deg"] = (
        round(float(math.degrees(math.acos(max(-1.0, min(1.0, left_down_cos))))), 3)
        if left_down_cos is not None else None
    )
    anti_flip_ok = bool(
        top_dx > 0.0
        and left_down_cos is not None
        and left_down_cos >= ANTI_FLIP_LEFT_COS
        and left_vec[1] > 0.0
    )
    out["anti_flip_ok"] = anti_flip_ok

    out["corners_in_image"] = bool(
        np.all(P[:, 0] >= 0.0) and np.all(P[:, 0] <= float(W - 1))
        and np.all(P[:, 1] >= 0.0) and np.all(P[:, 1] <= float(H - 1))
    )
    rough_area = max(1.0, rough_w * rough_h)
    quad_area = abs(area)
    size_sane = bool(0.15 * rough_area <= quad_area <= 2.5 * rough_area)
    out["size_sane"] = size_sane
    out["valid"] = bool(convex_ok and anti_flip_ok and size_sane)
    return out


def compute_inner_glow(
    primary: np.ndarray,
    halo_clean: np.ndarray,
    quad: np.ndarray,
    shrink: float = 0.30,
) -> Tuple[float, float, float]:
    """计算虚拟四边形内部（向质心收缩 30% 避开边框）的点阵发光能量。"""
    H, W = primary.shape[:2]
    P = np.asarray(quad, dtype=np.float64)
    centroid = P.mean(axis=0)
    inner = P + (centroid - P) * shrink
    x0 = max(0, int(math.floor(float(inner[:, 0].min()))))
    x1 = min(W, int(math.ceil(float(inner[:, 0].max()))) + 1)
    y0 = max(0, int(math.floor(float(inner[:, 1].min()))))
    y1 = min(H, int(math.ceil(float(inner[:, 1].max()))) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, 0.0
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    pts_local = np.round(inner - np.array([x0, y0])).astype(np.int32)
    cv2.fillPoly(mask, [pts_local], 255)
    sel = mask > 0
    if not sel.any():
        return 0.0, 0.0, 0.0
    vals = primary[y0:y1, x0:x1][sel].astype(np.float64)
    hvals = halo_clean[y0:y1, x0:x1][sel]
    glow_frac = float(((vals >= 110.0) | hvals).mean())
    p95 = float(np.percentile(vals, 95))
    mean = float(vals.mean())
    return glow_frac, p95, mean


def _evaluate_instance(
    bgr: np.ndarray,
    primary: np.ndarray,
    halo_clean: np.ndarray,
    support: np.ndarray,
    comp_crop: np.ndarray,
    bbox: Tuple[int, int, int, int],
    cand_idx: int,
    frame_id: str,
    seed: int,
    color: str,
    digit: int,
) -> Dict[str, Any]:
    """对单个候选区域执行完整四边脊线提取、拟合、虚拟交点与 tier 判定。"""
    H, W = bgr.shape[:2]
    x, y, w, h = bbox
    inst: Dict[str, Any] = {
        "instance_id": int(cand_idx),
        "label": f"{color}_d{digit}",
        "candidate_bbox_px": [int(x), int(y), int(w), int(h)],
        "tier": "ignore",
        "reasons": [],
        "quad_valid": False,
        "quad_px": None,
        "quad_norm": None,
        "bbox_xyxy_px": None,
        "bbox_norm": None,
        "apparent_w": None,
        "apparent_h": None,
        "aspect_wh": None,
        "avg_rmse_px": None,
        "max_rmse_px": None,
        "rmse_threshold_px": None,
        "quality_score": 0.0,
        "inner_glow_fraction": None,
        "inner_glow_p95": None,
        "inner_glow_mean": None,
        "near_dual_plate_overlap": False,
        "geometry": None,
        "rough_rect": None,
        "edges": {},
    }
    try:
        center, ew, eh, w0, h0 = _norm_rect_from_comp(comp_crop, x, y)
    except Exception as e:
        inst["reasons"].append(f"rough_rect_failed:{type(e).__name__}")
        return inst
    dim = min(w0, h0)
    if w0 < 10.0 or h0 < 10.0:
        inst["reasons"].append("rough_rect_too_small")
        return inst
    inst["rough_rect"] = {
        "center": [round(float(center[0]), 3), round(float(center[1]), 3)],
        "ew": [round(float(ew[0]), 6), round(float(ew[1]), 6)],
        "eh": [round(float(eh[0]), 6), round(float(eh[1]), 6)],
        "w0": round(float(w0), 3), "h0": round(float(h0), 3),
    }
    inlier_tau = max(1.5, 0.012 * dim)
    expected_tangents = [ew, ew, eh, eh]
    expected_normals = [eh, eh, ew, ew]
    edges: Dict[str, Dict[str, Any]] = {}
    for e in range(4):
        pts, uvals, ws, n_columns = extract_edge_ridge_points(primary, support, center, ew, eh, w0, h0, e)
        L = w0 if e < 2 else h0
        rng = np.random.default_rng(stable_seed(seed, frame_id, "cand", cand_idx, "edge", e))
        info = fit_line_ransac_irls(
            pts, uvals, ws, L, expected_tangents[e], expected_normals[e], rng, n_columns, inlier_tau
        )
        edges[EDGE_NAMES[e]] = info
    inst["edges"] = edges

    lines = [edges[name]["line"] for name in EDGE_NAMES]
    if any(l is None for l in lines):
        inst["reasons"].append("missing_edge_line")
        for name in EDGE_NAMES:
            if edges[name]["line"] is None:
                inst["reasons"].append(f"edge_{name}_fit_failed")
        return inst

    p0 = intersect_lines(lines[0], lines[2])
    p1 = intersect_lines(lines[0], lines[3])
    p2 = intersect_lines(lines[1], lines[3])
    p3 = intersect_lines(lines[1], lines[2])
    if any(p is None for p in (p0, p1, p2, p3)):
        inst["reasons"].append("parallel_lines_no_intersection")
        return inst
    quad = np.stack([p0, p1, p2, p3], axis=0)  # type: ignore[arg-type]
    geom = check_quad_geometry(quad, w0, h0, W, H)
    inst["geometry"] = geom
    if not geom["valid"]:
        if not geom["convex_clockwise"]:
            inst["reasons"].append("not_convex_clockwise_or_corner_sin_le_0.15")
        if not geom["anti_flip_ok"]:
            inst["reasons"].append("anti_flip_check_failed")
        if not geom["size_sane"]:
            inst["reasons"].append("quad_size_implausible")
        return inst

    quad_valid = True
    inst["quad_valid"] = True
    inst["quad_px"] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in quad]
    inst["quad_norm"] = [[round(float(p[0]) / W, 6), round(float(p[1]) / H, 6)] for p in quad]
    xs = quad[:, 0]
    ys = quad[:, 1]
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    inst["bbox_xyxy_px"] = [round(xmin, 3), round(ymin, 3), round(xmax, 3), round(ymax, 3)]
    bw = xmax - xmin
    bh = ymax - ymin
    inst["bbox_norm"] = [
        round((xmin + xmax) / 2.0 / W, 6), round((ymin + ymax) / 2.0 / H, 6),
        round(bw / W, 6), round(bh / H, 6),
    ]
    app_w = float((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2.0)
    app_h = float((np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2.0)
    aspect = app_w / max(app_h, 1e-6)
    inst["apparent_w"] = round(app_w, 3)
    inst["apparent_h"] = round(app_h, 3)
    inst["aspect_wh"] = round(aspect, 4)

    rmses = [edges[n]["rmse_px"] for n in EDGE_NAMES if edges[n]["rmse_px"] is not None]
    all_have_rmse = all(edges[n]["rmse_px"] is not None for n in EDGE_NAMES)
    if rmses:
        inst["avg_rmse_px"] = round(float(np.mean(rmses)), 4)
        inst["max_rmse_px"] = round(float(np.max(rmses)), 4)

    glow_frac, glow_p95, glow_mean = compute_inner_glow(primary, halo_clean, quad)
    inst["inner_glow_fraction"] = round(glow_frac, 4)
    inst["inner_glow_p95"] = round(glow_p95, 3)
    inst["inner_glow_mean"] = round(glow_mean, 3)

    rmse_tau = max(SILVER_RMSE_ABS, SILVER_RMSE_REL_W * app_w)
    inst["rmse_threshold_px"] = round(float(rmse_tau), 4)

    # ---- 综合质量分（0..1，确定性公式） ----
    rmse_term = math.exp(-(inst["avg_rmse_px"] or 0.0) / rmse_tau) if inst["avg_rmse_px"] is not None else 0.0
    cov_term = float(np.mean([min(1.0, max(0.0, float(edges[n]["coverage"])) / 0.6) for n in EDGE_NAMES]))
    inl_term = float(np.mean([
        min(1.0, edges[n]["inliers"] / max(1.0, 0.5 * edges[n]["n_columns"])) for n in EDGE_NAMES
    ]))
    if aspect >= MIN_ASPECT_WH:
        aspect_term = 1.0 if aspect <= 1.6 else max(0.5, 1.6 / aspect)
    else:
        aspect_term = max(0.0, aspect / MIN_ASPECT_WH) * 0.5
    glow_term = min(1.0, glow_frac / 0.10)
    quality = 0.40 * rmse_term + 0.20 * cov_term + 0.15 * inl_term + 0.10 * aspect_term + 0.15 * glow_term
    inst["quality_score"] = round(float(max(0.0, min(1.0, quality))), 4)

    # ---- silver 条件判定 ----
    reasons: List[str] = []
    if not all(edges[n]["ok"] for n in EDGE_NAMES):
        failed = [n for n in EDGE_NAMES if not edges[n]["ok"]]
        reasons.append("edge_fit_quality_failed:" + ",".join(failed))
    if not all_have_rmse or inst["avg_rmse_px"] is None or inst["max_rmse_px"] is None:
        reasons.append("rmse_missing")
    else:
        if inst["avg_rmse_px"] > rmse_tau or inst["max_rmse_px"] > rmse_tau:
            reasons.append(
                f"rmse_exceeds_threshold(avg={inst['avg_rmse_px']},max={inst['max_rmse_px']},tau={round(rmse_tau,3)})"
            )
    if aspect < MIN_ASPECT_WH:
        reasons.append(f"extreme_side_view_aspect_{aspect:.3f}_lt_{MIN_ASPECT_WH}")
    # 物理对边平行度与长度比硬校验（拦截边线误抓内部数字笔画导致的异常歪边梯形）
    _top_v = quad[1] - quad[0]
    _bot_v = quad[2] - quad[3]
    _left_v = quad[3] - quad[0]
    _right_v = quad[2] - quad[1]
    _ang_tb = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(_top_v, _bot_v)) / (float(np.linalg.norm(_top_v) * np.linalg.norm(_bot_v)) + 1e-9)))))
    _ang_lr = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(_left_v, _right_v)) / (float(np.linalg.norm(_left_v) * np.linalg.norm(_right_v)) + 1e-9)))))
    _ratio_tb = min(float(np.linalg.norm(_top_v)), float(np.linalg.norm(_bot_v))) / max(float(np.linalg.norm(_top_v)), float(np.linalg.norm(_bot_v)), 1e-9)
    _ratio_lr = min(float(np.linalg.norm(_left_v)), float(np.linalg.norm(_right_v))) / max(float(np.linalg.norm(_left_v)), float(np.linalg.norm(_right_v)), 1e-9)
    _max_opp_ang = max(_ang_tb, _ang_lr)
    _min_opp_ratio = min(_ratio_tb, _ratio_lr)
    inst["opp_edge_max_angle_deg"] = round(_max_opp_ang, 3)
    inst["opp_edge_min_ratio"] = round(_min_opp_ratio, 4)
    if _max_opp_ang > MAX_OPPOSITE_EDGE_ANGLE_DEG or _min_opp_ratio < MIN_OPPOSITE_EDGE_RATIO:
        reasons.append(
            f"skewed_opposite_edge(max_ang={_max_opp_ang:.1f}deg,min_ratio={_min_opp_ratio:.2f})"
        )
    if not geom["corners_in_image"]:
        reasons.append("quad_corner_out_of_image")
    if glow_frac < SILVER_GLOW_FRACTION_MIN or glow_p95 < SILVER_GLOW_P95_MIN:
        reasons.append(
            f"insufficient_inner_glow(frac={glow_frac:.4f},p95={glow_p95:.1f})"
        )
    inst["reasons"] = reasons
    inst["tier"] = "silver" if not reasons else "review"
    return inst


@dataclass
class AnalyzeResult:
    instances: List[Dict[str, Any]]
    frame_tier: str
    has_unlabeled_salient_fg: bool
    uncovered_salient_pixels: int
    total_halo_clean_pixels: int
    n_candidates: int
    dual_plate: bool
    n_static_mask_pixels: int


def analyze_frame(
    bgr: np.ndarray,
    color: str,
    digit: int,
    static_mask: Optional[np.ndarray],
    frame_id: str,
    seed: int,
    setup: str = "",
) -> AnalyzeResult:
    H, W = bgr.shape[:2]
    min_cand_dim = SETUP_MIN_CANDIDATE_MAX_DIM.get(setup, 0.0)
    halo_raw, primary = compute_halo_and_primary(bgr, color)
    if static_mask is not None:
        halo_clean = halo_raw & (~static_mask)
    else:
        halo_clean = halo_raw
    total_halo_px = int(halo_clean.sum())

    m = halo_clean.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mc = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    n_lab, lab, stats, _cents = cv2.connectedComponentsWithStats(mc, 8)

    raw_cands: List[Tuple[int, int]] = []
    for j in range(1, n_lab):
        x, y, w, h, a = (int(stats[j, k]) for k in range(5))
        if a < CAND_MIN_AREA or min(w, h) < CAND_MIN_SIDE:
            continue
        if max(w, h) < min_cand_dim:
            continue
        if static_mask is None:
            if not _fallback_comp_passes(bgr, (x, y, w, h)):
                continue
        raw_cands.append((a, j))
    raw_cands.sort(key=lambda t: (-t[0], t[1]))

    accepted: List[Tuple[int, int, Tuple[int, int, int, int]]] = []  # (j, area, bbox)
    for a, j in raw_cands:
        x, y, w, h = (int(stats[j, k]) for k in range(4))
        contained = False
        for _aj, _aa, (ax, ay, aw, ah) in accepted:
            ix0 = max(x, ax)
            iy0 = max(y, ay)
            ix1 = min(x + w, ax + aw)
            iy1 = min(y + h, ay + ah)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                if inter / float(w * h) > 0.5:
                    contained = True
                    break
        if contained:
            continue
        accepted.append((j, a, (x, y, w, h)))
        if len(accepted) >= MAX_INSTANCES:
            break

    support = None
    instances: List[Dict[str, Any]] = []
    if accepted:
        support = cv2.dilate(halo_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (RIDGE_SUPPORT_DILATE_K, RIDGE_SUPPORT_DILATE_K)))
        for cand_idx, (j, _a, (x, y, w, h)) in enumerate(accepted):
            comp_crop = (lab[y:y + h, x:x + w] == j)
            inst = _evaluate_instance(
                bgr, primary, halo_clean, support, comp_crop, (x, y, w, h),
                cand_idx, frame_id, seed, color, digit,
            )
            instances.append(inst)

    # ---- 双板/多实例极近粘连判定 ----
    valid_idxs = [i for i, inst in enumerate(instances) if inst["quad_valid"]]
    for ii in range(len(valid_idxs)):
        for jj in range(ii + 1, len(valid_idxs)):
            ia, ib = valid_idxs[ii], valid_idxs[jj]
            A = instances[ia]
            B = instances[ib]
            pa = np.asarray(A["quad_px"], dtype=np.float32)
            pb = np.asarray(B["quad_px"], dtype=np.float32)
            area_a = abs(polygon_signed_area(pa.astype(np.float64)))
            area_b = abs(polygon_signed_area(pb.astype(np.float64)))
            try:
                inter_area, _ = cv2.intersectConvexConvex(pa, pb)
                inter_area = float(inter_area)
            except Exception:
                inter_area = 0.0
            overlap_ratio = inter_area / max(1e-6, min(area_a, area_b))
            ax0, ay0, ax1, ay1 = A["bbox_xyxy_px"]
            bx0, by0, bx1, by1 = B["bbox_xyxy_px"]
            gx = max(0.0, max(ax0, bx0) - min(ax1, bx1))
            gy = max(0.0, max(ay0, by0) - min(ay1, by1))
            gap = math.hypot(gx, gy)
            max_dim = max(A["apparent_w"], A["apparent_h"], B["apparent_w"], B["apparent_h"])
            near = bool(overlap_ratio > 0.12 or gap < 0.05 * max_dim)
            if near:
                for cur in (A, B):
                    cur["near_dual_plate_overlap"] = True
                    if cur["tier"] == "silver":
                        cur["tier"] = "review"
                    if "near_dual_plate_overlap" not in cur["reasons"]:
                        cur["reasons"].append("near_dual_plate_overlap")

    # ---- 未被有效四点解释的显著前景（隔离带/漏检 -> Ignore Mask，绝不当作负样本） ----
    covered = np.zeros((H, W), dtype=np.uint8)
    valid_quads = [inst for inst in instances if inst["quad_valid"]]
    if valid_quads:
        max_margin = 0
        for inst in valid_quads:
            poly = np.round(np.asarray(inst["quad_px"], dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(covered, [poly], 255)
            margin = int(round(0.09 * max(inst["apparent_w"], inst["apparent_h"]))) + 5
            max_margin = max(max_margin, margin)
            # 用粗折线把多边形边界向外扩 margin（避免大核 dilate 的高开销）
            cv2.polylines(covered, [poly], True, 255, thickness=2 * max_margin + 1)
        covered_bool = covered > 0
    else:
        covered_bool = np.zeros((H, W), dtype=bool)
    uncovered = halo_clean & (~covered_bool)
    uncovered_salient = 0
    if uncovered.any():
        n_u, _lu, stats_u, _cu = cv2.connectedComponentsWithStats(uncovered.astype(np.uint8), 8)
        for k in range(1, n_u):
            ux, uy, uw, uh, ua = (int(stats_u[k, c]) for c in range(5))
            # 仅统计“装甲板量级”的未解释前景（排除舵机小 LED、背景小光点等非板状杂光）
            if ua < UNLABELED_SALIENT_MIN_PX:
                continue
            if min(uw, uh) < CAND_MIN_SIDE or max(uw, uh) < min_cand_dim:
                continue
            uncovered_salient += ua
    has_unlabeled = bool(uncovered_salient >= UNLABELED_SALIENT_MIN_PX)
    if not valid_quads and not has_unlabeled and total_halo_px >= max(UNLABELED_SALIENT_MIN_PX * 3, 1200):
        has_unlabeled = True
        uncovered_salient = max(uncovered_salient, total_halo_px)

    # ---- 整帧分级 ----
    if valid_quads and all(inst["tier"] == "silver" for inst in instances) and not has_unlabeled:
        frame_tier = "silver"
    elif valid_quads:
        frame_tier = "review"
    else:
        frame_tier = "ignore"

    return AnalyzeResult(
        instances=instances,
        frame_tier=frame_tier,
        has_unlabeled_salient_fg=has_unlabeled,
        uncovered_salient_pixels=int(uncovered_salient),
        total_halo_clean_pixels=total_halo_px,
        n_candidates=len(accepted),
        dual_plate=len(instances) >= 2,
        n_static_mask_pixels=int(static_mask.sum()) if static_mask is not None else 0,
    )


# ---------------------------------------------------------------------------
# 静态背景光晕掩膜（按视频，从 manifest 抽样帧估计）
# ---------------------------------------------------------------------------

def _static_mask_cache_path(out_dir: Path, video_key: str) -> Path:
    return out_dir / "cache" / "static_masks" / f"{video_key}.npz"


def _static_mask_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    color = task["color"]
    paths: List[str] = task["frame_paths"]
    K = len(paths)
    acc = None
    for p in paths:
        bgr = cv2.imread(p)
        if bgr is None:
            raise RuntimeError(f"无法读取静态背景采样帧: {p}")
        halo, _ = compute_halo_and_primary(bgr, color)
        acc = halo.astype(np.uint16) if acc is None else (acc + halo)
    H, W = acc.shape
    frac = acc.astype(np.float32) / float(K)
    static = (frac >= STATIC_MASK_THRESHOLD).astype(np.uint8) * 255
    static = cv2.morphologyEx(static, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STATIC_MASK_CLOSE_K, STATIC_MASK_CLOSE_K)))
    static = cv2.dilate(static, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STATIC_MASK_DILATE_K, STATIC_MASK_DILATE_K)))
    mask = np.packbits((static > 0).reshape(-1))
    cache_path = Path(task["cache_path"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "video_key": task["video_key"], "color": color, "K": K,
        "frame_ids": task["frame_ids"], "height": H, "width": W,
        "threshold": STATIC_MASK_THRESHOLD, "halo_metric": HALO_METRIC_VERSION,
        "sample_hash": task["sample_hash"],
    }
    tmp = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}.npz")
    with open(tmp, "wb") as f:
        np.savez(f, mask= mask, meta=np.array(json.dumps(meta, ensure_ascii=False)))
    os.replace(tmp, cache_path)
    return {
        "kind": "static",
        "video_key": task["video_key"],
        "seconds": round(time.time() - t0, 3),
        "static_pixels": int((static > 0).sum()),
        "cache_path": str(cache_path),
    }


def load_static_mask(mask_path: Optional[str], H: int, W: int) -> Optional[np.ndarray]:
    if not mask_path:
        return None
    try:
        with np.load(mask_path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"].item()))
            packed = np.asarray(z["mask"], dtype=np.uint8)
        if int(meta.get("height", -1)) != H or int(meta.get("width", -1)) != W:
            return None
        bits = np.unpackbits(packed)[: H * W]
        return bits.reshape(H, W).astype(bool)
    except Exception:
        return None


def ensure_static_masks(
    needed_video_keys: Set[str],
    manifest_by_video: Dict[str, List[Dict[str, Any]]],
    keyframes_dir: Path,
    out_dir: Path,
    workers: int,
) -> Dict[str, Optional[str]]:
    """为每个需要的视频计算/复用静态背景光晕掩膜，返回 video_key -> mask_path。"""
    result: Dict[str, Optional[str]] = {}
    tasks: List[Dict[str, Any]] = []
    for vk in sorted(needed_video_keys):
        recs = manifest_by_video.get(vk, [])
        recs = sorted(recs, key=lambda r: int(r.get("frame_idx", 0)))
        if len(recs) < 3:
            result[vk] = None
            continue
        K = min(STATIC_MASK_FRAMES, len(recs))
        picks = [recs[int(i * len(recs) / K)] for i in range(K)]
        frame_ids = [str(r["frame_id"]) for r in picks]
        sample_key = (
            f"{HALO_METRIC_VERSION}|{STATIC_MASK_THRESHOLD}|{STATIC_MASK_CLOSE_K}|{STATIC_MASK_DILATE_K}|"
            + "|".join(frame_ids)
        )
        sample_hash = hashlib.sha256(sample_key.encode("utf-8")).hexdigest()[:16]
        cache_path = _static_mask_cache_path(out_dir, vk)
        if cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as z:
                    meta = json.loads(str(z["meta"].item()))
                if meta.get("sample_hash") == sample_hash:
                    result[vk] = str(cache_path)
                    continue
            except Exception:
                pass
        tasks.append({
            "video_key": vk,
            "color": str(recs[0]["color"]),
            "frame_ids": frame_ids,
            "frame_paths": [str((keyframes_dir / str(picks[i]["image_path"])).resolve()) for i in range(K)],
            "sample_hash": sample_hash,
            "cache_path": str(cache_path),
        })
    if tasks:
        print(f"[static] 计算 {len(tasks)} 个视频的静态背景光晕掩膜（缓存复用 {len([v for v in result.values() if v])} 个）...", flush=True)
        res = run_parallel_tasks(_static_mask_worker, tasks, workers, label="static")
        for task, r in zip(tasks, res):
            result[task["video_key"]] = str(r["cache_path"])
        print(f"[static] 完成，static_px 中位数={int(np.median([r['static_pixels'] for r in res]))}", flush=True)
    return result


# ---------------------------------------------------------------------------
# 叠加绘制（3x Gold 裁剪图 / QA 拼图 共用）
# ---------------------------------------------------------------------------

EDGE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "top": (0, 255, 255),      # yellow
    "bottom": (255, 255, 0),   # cyan
    "left": (255, 0, 255),     # magenta
    "right": (0, 255, 0),      # green
}


def _clip_line_to_rect(px: float, py: float, dx: float, dy: float,
                       x0: float, y0: float, x1: float, y1: float) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Liang-Barsky：把直线 p + t*d 裁剪到矩形 [x0,x1]x[y0,y1]。"""
    t0, t1 = -1e9, 1e9
    for p, d, lo, hi in ((px, dx, x0, x1), (py, dy, y0, y1)):
        if abs(d) < 1e-12:
            if p < lo or p > hi:
                return None
            continue
        a = (lo - p) / d
        b = (hi - p) / d
        if a > b:
            a, b = b, a
        t0 = max(t0, a)
        t1 = min(t1, b)
        if t0 > t1:
            return None
    return (px + t0 * dx, py + t0 * dy), (px + t1 * dx, py + t1 * dy)


def _put_text_outline(img: np.ndarray, text: str, org: Tuple[int, int], scale: float,
                      color: Tuple[int, int, int] = (255, 255, 255), thickness: int = 1) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_instances_overlay(
    canvas: np.ndarray,
    instances: List[Dict[str, Any]],
    origin: Tuple[float, float],
    sx: float,
    sy: float,
    crop_rect_orig: Tuple[float, float, float, float],
    point_radius: int = 5,
    line_thickness: int = 1,
    font_scale: float = 0.5,
) -> None:
    """在画布上绘制 4 条拟合延长直线、虚拟交点 P0..P3 与失败候选框。"""
    ox, oy = origin
    rx0, ry0, rx1, ry1 = crop_rect_orig

    def to_canvas(p: Sequence[float]) -> Tuple[int, int]:
        return int(round((float(p[0]) - ox) * sx)), int(round((float(p[1]) - oy) * sy))

    for inst in instances:
        idx = int(inst.get("instance_id", 0))
        if inst.get("quad_valid") and inst.get("quad_px"):
            for edge_name in EDGE_NAMES:
                line = inst.get("edges", {}).get(edge_name, {}).get("line")
                if not line:
                    continue
                nx, ny = float(line["normal"][0]), float(line["normal"][1])
                c = float(line["c"])
                base = np.array([nx * c, ny * c], dtype=np.float64)
                dirv = np.array([-ny, nx], dtype=np.float64)
                clipped = _clip_line_to_rect(float(base[0]), float(base[1]), float(dirv[0]), float(dirv[1]),
                                             rx0, ry0, rx1, ry1)
                if clipped is None:
                    continue
                a, b = clipped
                cv2.line(canvas, to_canvas(a), to_canvas(b), EDGE_COLORS_BGR[edge_name], line_thickness, cv2.LINE_AA)
            quad = inst["quad_px"]
            for k in range(4):
                pt = to_canvas(quad[k])
                cv2.circle(canvas, pt, point_radius, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, max(1, point_radius - 2), (255, 255, 255), -1, cv2.LINE_AA)
                _put_text_outline(canvas, f"P{k}", (pt[0] + point_radius + 2, pt[1] - point_radius),
                                  max(0.35, font_scale), (0, 0, 255), 1)
        else:
            cb = inst.get("candidate_bbox_px")
            if cb:
                x, y, w, h = cb
                p0 = to_canvas((x, y))
                p1 = to_canvas((x + w, y + h))
                cv2.rectangle(canvas, p0, p1, (0, 140, 255), max(1, line_thickness + 1))
                _put_text_outline(canvas, f"C{idx}:no-quad", (p0[0] + 3, max(12, p0[1] - 4)),
                                  max(0.35, font_scale * 0.9), (0, 140, 255), 1)


def _bbox_gap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    gx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(gx, gy)


def _bbox_union(boxes: Sequence[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    )


def frame_target_bbox(result: Dict[str, Any], W: int, H: int) -> Tuple[float, float, float, float]:
    """返回帧内目标裁剪区域 bbox (x0,y0,x1,y1)。

    优先围绕有效四点四边形聚合；失败候选仅在靠近主目标簇（同一机器人/相邻侧板）时纳入，
    避免背景远处小光斑把裁剪框拉得过大。
    """
    insts = result.get("instances", [])
    valid = [inst for inst in insts if inst.get("quad_valid") and inst.get("bbox_xyxy_px")]
    valid_ids = {int(inst.get("instance_id", -1)) for inst in valid}
    boxes: List[Tuple[float, float, float, float]] = []
    if valid:
        boxes = [tuple(float(v) for v in inst["bbox_xyxy_px"]) for inst in valid]  # type: ignore[misc]
        union = _bbox_union(boxes)
        span = max(union[2] - union[0], union[3] - union[1])
        near_thresh = max(1.5 * span + 60.0, 200.0)
        for inst in insts:
            if int(inst.get("instance_id", -1)) in valid_ids:
                continue
            cb = inst.get("candidate_bbox_px")
            if not cb:
                continue
            x, y, w, h = cb
            b = (float(x), float(y), float(x + w), float(y + h))
            if _bbox_gap(b, union) <= near_thresh:
                boxes.append(b)
    elif insts:
        cand_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
        for inst in insts:
            cb = inst.get("candidate_bbox_px")
            if cb:
                x, y, w, h = cb
                cand_boxes.append((int(w * h), (float(x), float(y), float(x + w), float(y + h))))
        if cand_boxes:
            cand_boxes.sort(key=lambda t: (-t[0], t[1][0], t[1][1]))
            anchor = cand_boxes[0][1]
            span = max(anchor[2] - anchor[0], anchor[3] - anchor[1])
            near_thresh = max(1.5 * span + 60.0, 200.0)
            boxes = [anchor]
            for _a, b in cand_boxes[1:]:
                if _bbox_gap(b, anchor) <= near_thresh:
                    boxes.append(b)
    if not boxes:
        cx, cy = W / 2.0, H / 2.0
        return (cx - 300.0, cy - 200.0, cx + 300.0, cy + 200.0)
    return _bbox_union(boxes)


def compute_crop_rect(
    target: Tuple[float, float, float, float],
    W: int, H: int,
    pad_frac: float = 0.35,
    min_pad: float = 30.0,
    target_aspect: Optional[float] = None,
) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = target
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    pad = max(min_pad, pad_frac * max(bw, bh))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    cw = bw + 2.0 * pad
    ch = bh + 2.0 * pad
    if target_aspect is not None and target_aspect > 0:
        if cw / ch < target_aspect:
            cw = ch * target_aspect
        else:
            ch = cw / target_aspect
    # 限制在图像内并尽量保持目标在中心
    if cw > W:
        cw = float(W)
    if ch > H:
        ch = float(H)
    ix0 = int(round(cx - cw / 2.0))
    iy0 = int(round(cy - ch / 2.0))
    ix0 = max(0, min(W - int(round(cw)), ix0))
    iy0 = max(0, min(H - int(round(ch)), iy0))
    ix1 = min(W, ix0 + int(round(cw)))
    iy1 = min(H, iy0 + int(round(ch)))
    if ix1 <= ix0:
        ix1 = min(W, ix0 + 1)
    if iy1 <= iy0:
        iy1 = min(H, iy0 + 1)
    return ix0, iy0, ix1, iy1


def format_instance_text(inst: Dict[str, Any], compact: bool = False) -> List[str]:
    idx = int(inst.get("instance_id", 0))
    lines: List[str] = []
    if compact:
        avg = inst.get("avg_rmse_px")
        mx = inst.get("max_rmse_px")
        rtxt = f"rmse={avg:.2f}/{mx:.2f}" if avg is not None and mx is not None else "rmse=-"
        lines.append(f"L{idx} {inst.get('tier')} q={inst.get('quality_score', 0):.2f} {rtxt} asp={inst.get('aspect_wh')}")
        return lines
    avg = inst.get("avg_rmse_px")
    mx = inst.get("max_rmse_px")
    lines.append(
        f"L{idx} {inst.get('tier')} q={inst.get('quality_score', 0):.3f} "
        f"avg_rmse={avg if avg is not None else '-'} max_rmse={mx if mx is not None else '-'} "
        f"w={inst.get('apparent_w')} h={inst.get('apparent_h')} asp={inst.get('aspect_wh')}"
    )
    if inst.get("edges"):
        parts = []
        for n in EDGE_NAMES:
            e = inst["edges"].get(n, {})
            rv = e.get("rmse_px")
            parts.append(
                f"{n[0].upper()}:n={e.get('inliers', 0)}/{e.get('n_ridge_points', 0)}"
                f",r={rv if rv is not None else '-'},c={e.get('coverage', 0):.2f}"
            )
        lines.append("  " + " | ".join(parts))
    if inst.get("reasons"):
        lines.append("  reasons: " + ",".join(str(x) for x in inst["reasons"]))
    return lines


def render_gold_zoom_crop(
    bgr: np.ndarray,
    record: Dict[str, Any],
    out_path: Path,
    scale: float = 3.0,
) -> None:
    """为 Gold 帧生成目标区域 3x 放大裁剪叠加图。"""
    H, W = bgr.shape[:2]
    insts = record["instances"]
    target = frame_target_bbox(record, W, H)
    x0, y0, x1, y1 = compute_crop_rect(target, W, H, pad_frac=0.35, min_pad=30.0)
    crop = bgr[y0:y1, x0:x1]
    # 正常目标区域严格 3x；仅在极端大裁剪（最长边 > 5000/3 px）时降采样防止生成超大图
    scale_eff = min(float(scale), 5000.0 / float(max(1, crop.shape[0], crop.shape[1])))
    out_w = max(1, int(round(crop.shape[1] * scale_eff)))
    out_h = max(1, int(round(crop.shape[0] * scale_eff)))
    canvas = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    sx = out_w / float(max(1, crop.shape[1]))
    sy = out_h / float(max(1, crop.shape[0]))
    font_scale = max(0.38, min(0.85, out_w / 1300.0))
    line_thickness = max(1, int(round(min(sx, sy) / 1.8)))
    point_radius = max(4, int(round(2.2 * min(sx, sy))))
    draw_instances_overlay(
        canvas, insts, (x0, y0), sx, sy, (x0, y0, x1, y1),
        point_radius=point_radius, line_thickness=line_thickness, font_scale=font_scale * 1.1,
    )
    raw_lines: List[str] = [
        f"{record['frame_id']} | {record['setup']} {record['color']} d{int(record['digit'])} | "
        f"tier={record['tier']} | split={record.get('video_holdout_split')} | hard={record.get('is_hard')}"
    ]
    for inst in insts:
        raw_lines.extend(format_instance_text(inst, compact=False))
    if record.get("has_unlabeled_salient_fg"):
        raw_lines.append(f"has_unlabeled_salient_fg=True uncovered={record.get('uncovered_salient_pixels')}px")
    if not insts:
        raw_lines.append("no armor-like candidate found")
    max_chars = max(30, int((out_w - 16) / max(1.0, font_scale * 17.5)))
    lines: List[str] = []
    for ln in raw_lines:
        wrapped = textwrap.wrap(ln, width=max_chars, subsequent_indent="  ",
                                break_long_words=True, break_on_hyphens=False)
        lines.extend(wrapped if wrapped else [""])
    y_text = int(8 + font_scale * 22)
    line_step = int(round(font_scale * 30))
    for ln in lines:
        if y_text > out_h - 4:
            break
        _put_text_outline(canvas, ln, (8, y_text), font_scale, (255, 255, 255), 1)
        y_text += line_step
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"JPEG encode failed: {out_path}")
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, out_path)


# ---------------------------------------------------------------------------
# 帧处理 worker（模块 A/B/C 输出）
# ---------------------------------------------------------------------------

def write_yolo_pose_label(
    path: Path,
    instances: List[Dict[str, Any]],
    color: str,
    W: int,
    H: int,
) -> None:
    cls = YOLO_CLASS_ID[color]
    lines: List[str] = []
    for inst in instances:
        if inst.get("tier") != "silver" or not inst.get("quad_valid"):
            continue
        quad = inst["quad_px"]
        xs = [float(p[0]) / W for p in quad]
        ys = [float(p[1]) / H for p in quad]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        vals = [
            float(cls),
            (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, xmax - xmin, ymax - ymin,
        ]
        for k in range(4):
            vals.extend([xs[k], ys[k], 2.0])
        lines.append(" ".join(f"{v:.6f}" if i > 0 else str(int(cls)) for i, v in enumerate(vals)))
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def write_labelme_gold(
    path: Path,
    record: Dict[str, Any],
    image_abs: Path,
    W: int,
    H: int,
) -> None:
    """导出 LabelMe 兼容 JSON（4 点多边形预标 + label + tier + video_holdout_split）。"""
    rel_image = os.path.relpath(str(image_abs), str(path.parent))
    split = record.get("video_holdout_split")
    shapes: List[Dict[str, Any]] = []
    for inst in record["instances"]:
        label = f"{record['color']}_d{int(record['digit'])}"
        itier = str(inst.get("tier", "review")).strip().lower()
        if inst.get("quad_valid") and inst.get("quad_px"):
            pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in inst["quad_px"]]
            desc = json.dumps({
                "tier": itier,
                "video_holdout_split": split,
                "instance_id": int(inst["instance_id"]),
                "quality_score": inst.get("quality_score"),
                "avg_rmse_px": inst.get("avg_rmse_px"),
                "max_rmse_px": inst.get("max_rmse_px"),
                "apparent_w": inst.get("apparent_w"),
                "apparent_h": inst.get("apparent_h"),
                "aspect_wh": inst.get("aspect_wh"),
                "reasons": inst.get("reasons", []),
            }, ensure_ascii=False)
            shapes.append({
                "label": label,
                "points": pts,
                "group_id": None,
                "description": desc,
                "shape_type": "polygon",
                "flags": {
                    "unverified_bbox": False,
                    "tier_silver": itier == "silver",
                    "tier_review": itier == "review",
                    "tier_ignore": itier == "ignore",
                },
            })
        elif inst.get("candidate_bbox_px"):
            # 拟合失败/几何无效的候选：仅用于人工复核定位，给出候选 bbox 的 4 点占位多边形，
            # 显式标记 unverified_bbox=true（绝非 RANSAC 虚拟交点，也不会进入 silver/YOLO 标签）。
            x, y, w, h = [float(v) for v in inst["candidate_bbox_px"]]
            pts = [[round(x, 3), round(y, 3)], [round(x + w, 3), round(y, 3)],
                   [round(x + w, 3), round(y + h, 3)], [round(x, 3), round(y + h, 3)]]
            desc = json.dumps({
                "tier": itier,
                "video_holdout_split": split,
                "instance_id": int(inst["instance_id"]),
                "quality_score": inst.get("quality_score"),
                "reasons": inst.get("reasons", []),
            }, ensure_ascii=False)
            shapes.append({
                "label": label,
                "points": pts,
                "group_id": None,
                "description": desc,
                "shape_type": "polygon",
                "flags": {
                    "unverified_bbox": True,
                    "tier_silver": False,
                    "tier_review": itier == "review",
                    "tier_ignore": itier == "ignore",
                },
            })
    ftier = str(record.get("tier", "review")).strip().lower()
    obj = {
        "version": "5.0.1",
        "flags": {
            "has_unlabeled_salient_fg": bool(record["has_unlabeled_salient_fg"]),
            "is_hard": bool(record.get("is_hard", False)),
            "tier_silver": ftier == "silver",
            "tier_review": ftier == "review",
            "tier_ignore": ftier == "ignore",
        },
        "shapes": shapes,
        "imagePath": rel_image,
        "imageData": None,
        "imageHeight": int(H),
        "imageWidth": int(W),
        "frame_id": record["frame_id"],
        "tier": ftier,
        "video_holdout_split": split,
        "setup": record["setup"],
        "color": record["color"],
        "digit": int(record["digit"]),
        "n_instances": int(record["n_instances"]),
        "motion_score": record.get("motion_score"),
        "blur_score": record.get("blur_score"),
    }
    write_json_atomic(path, obj)


def _process_frame_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    fid = str(task["frame_id"])
    color = str(task["color"])
    digit = int(task["digit"])
    image_abs = Path(task["image_path_abs"])
    bgr = cv2.imread(str(image_abs), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"无法读取图片: {image_abs}")
    H, W = bgr.shape[:2]
    static_mask = load_static_mask(task.get("static_mask_path"), H, W)
    res = analyze_frame(bgr, color, digit, static_mask, fid, int(task["seed"]), setup=str(task["setup"]))

    out_dir = Path(task["out_dir"])
    yolo_dir = out_dir / "labels_silver_stage1"
    labelme_dir = out_dir / "gold_review" / "labelme"
    crop_dir = out_dir / "gold_review" / "crops"

    # 记录结构化结果
    record: Dict[str, Any] = {
        "frame_id": fid,
        "image_path": task["image_path_rel"],
        "source_video": task.get("source_video"),
        "setup": task["setup"],
        "color": color,
        "digit": digit,
        "video_id": str(task.get("video_id", "")),
        "video_key": str(task.get("video_key", "")),
        "frame_idx": int(task.get("frame_idx", 0)),
        "timestamp_sec": task.get("timestamp_sec"),
        "motion_score": task.get("motion_score"),
        "blur_score": task.get("blur_score"),
        "is_gold_candidate": bool(task.get("is_gold", False)),
        "is_hard": task.get("is_hard"),
        "video_holdout_split": task.get("video_holdout_split"),
        "image_width": int(W),
        "image_height": int(H),
        "tier": res.frame_tier,
        "has_unlabeled_salient_fg": bool(res.has_unlabeled_salient_fg),
        "uncovered_salient_pixels": int(res.uncovered_salient_pixels),
        "total_halo_clean_pixels": int(res.total_halo_clean_pixels),
        "n_static_mask_pixels": int(res.n_static_mask_pixels),
        "n_candidates": int(res.n_candidates),
        "n_instances": len(res.instances),
        "n_valid_quads": sum(1 for inst in res.instances if inst["quad_valid"]),
        "n_silver_instances": sum(1 for inst in res.instances if inst["tier"] == "silver"),
        "n_review_instances": sum(1 for inst in res.instances if inst["tier"] == "review"),
        "n_ignore_instances": sum(1 for inst in res.instances if inst["tier"] == "ignore"),
        "dual_plate": bool(res.dual_plate),
        "instances": res.instances,
    }

    # ---- YOLO-Pose silver 标签（仅 silver 帧） ----
    yolo_path = yolo_dir / f"{fid}.txt"
    if record["tier"] == "silver":
        yolo_dir.mkdir(parents=True, exist_ok=True)
        write_yolo_pose_label(yolo_path, res.instances, color, W, H)
        record["yolo_label_path"] = f"labels_silver_stage1/{fid}.txt"
    else:
        record["yolo_label_path"] = None
        if yolo_path.is_file():
            try:
                yolo_path.unlink()
            except OSError:
                pass

    # ---- Gold review 包（LabelMe JSON + 3x 裁剪叠加图） ----
    if task.get("is_gold", False):
        labelme_dir.mkdir(parents=True, exist_ok=True)
        crop_dir.mkdir(parents=True, exist_ok=True)
        lm_path = labelme_dir / f"{fid}.json"
        crop_path = crop_dir / f"{fid}_zoom3x.jpg"
        write_labelme_gold(lm_path, record, image_abs, W, H)
        render_gold_zoom_crop(bgr, record, crop_path, scale=3.0)
        record["gold_labelme_path"] = f"gold_review/labelme/{fid}.json"
        record["gold_crop_path"] = f"gold_review/crops/{fid}_zoom3x.jpg"
    else:
        record["gold_labelme_path"] = None
        record["gold_crop_path"] = None

    return {
        "kind": "frame",
        "record": record,
        "seconds": round(time.time() - t0, 3),
    }


def run_parallel_tasks(func: Any, tasks: List[Dict[str, Any]], workers: int, label: str) -> List[Dict[str, Any]]:
    total = len(tasks)
    results: List[Optional[Dict[str, Any]]] = [None] * total

    def _log(done: int, res: Dict[str, Any]) -> None:
        if res.get("kind") == "frame":
            rec = res["record"]
            print(
                f"[{label} {done}/{total}] {rec['frame_id']}: tier={rec['tier']} inst={rec['n_instances']} "
                f"valid={rec['n_valid_quads']} unlabeled_fg={int(rec['has_unlabeled_salient_fg'])} "
                f"time={res['seconds']:.2f}s",
                flush=True,
            )
        else:
            print(
                f"[{label} {done}/{total}] {res.get('video_key')}: static_px={res.get('static_pixels')} "
                f"time={res.get('seconds')}s",
                flush=True,
            )

    if workers <= 1 or total <= 1:
        for i, task in enumerate(tasks):
            try:
                res = func(task)
            except Exception as e:
                raise RuntimeError(f"[{label}] 任务失败 ({task.get('frame_id', task.get('video_key'))}): {type(e).__name__}: {e}") from e
            results[i] = res
            _log(i + 1, res)
        return [r for r in results if r is not None]

    ctx = mp.get_context("spawn")
    done = 0
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            fut_map = {ex.submit(func, task): i for i, task in enumerate(tasks)}
            for fut in concurrent.futures.as_completed(fut_map):
                i = fut_map[fut]
                res = fut.result()
                results[i] = res
                done += 1
                _log(done, res)
    except Exception as e:
        raise RuntimeError(f"[{label}] 并行任务失败: {type(e).__name__}: {e}") from e
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# 帧清单加载 / --limit 分层抽样
# ---------------------------------------------------------------------------

def load_manifest(keyframes_dir: Path) -> List[Dict[str, Any]]:
    path = keyframes_dir / "manifest.jsonl"
    if not path.is_file():
        return []
    recs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                recs.append(json.loads(s))
    return recs


def load_video_holdout_split_map(keyframes_dir: Path) -> Dict[str, str]:
    path = keyframes_dir / "splits" / "video_holdout.json"
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        out: Dict[str, str] = {}
        for sname in ("train", "val", "test"):
            for fid in obj.get("splits", {}).get(sname, []) or []:
                out[str(fid)] = sname
        return out
    except Exception:
        return {}


def load_input_frames(
    keyframes_dir: Path,
    only_gold: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Set[str]]:
    """返回 (待处理帧清单, manifest按video_key分组(用于静态掩膜), gold_ids)。"""
    manifest = load_manifest(keyframes_dir)
    manifest_by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in manifest:
        manifest_by_video[str(r.get("video_key", ""))].append(r)

    gold_items: List[Dict[str, Any]] = []
    gold_path = keyframes_dir / "splits" / "gold_seed_candidates.json"
    if gold_path.is_file():
        try:
            gold_items = json.loads(gold_path.read_text(encoding="utf-8")).get("items", []) or []
        except Exception:
            gold_items = []
    gold_by_id = {str(it["frame_id"]): it for it in gold_items}
    split_map = load_video_holdout_split_map(keyframes_dir)

    if only_gold:
        if not gold_items:
            raise RuntimeError(f"--only-gold 需要 Gold 候选集: {gold_path} 不存在或为空")
        frames: List[Dict[str, Any]] = []
        for it in gold_items:
            r = dict(it)
            r["is_gold"] = True
            r["video_holdout_split"] = it.get("video_holdout_split") or split_map.get(str(it["frame_id"]))
            frames.append(r)
        return frames, manifest_by_video, set(gold_by_id.keys())

    if not manifest:
        raise RuntimeError(f"未找到 manifest.jsonl 且未使用 --only-gold: {keyframes_dir / 'manifest.jsonl'}")
    frames = []
    for m in manifest:
        r = dict(m)
        fid = str(r["frame_id"])
        r["is_gold"] = fid in gold_by_id
        if r["is_gold"]:
            gi = gold_by_id[fid]
            r["is_hard"] = gi.get("is_hard")
            r["video_holdout_split"] = gi.get("video_holdout_split") or split_map.get(fid)
        else:
            r["is_hard"] = None
            r["video_holdout_split"] = split_map.get(fid)
        frames.append(r)
    return frames, manifest_by_video, set(gold_by_id.keys())


def sample_frames_limit(frames: List[Dict[str, Any]], limit: Optional[int], seed: int) -> List[Dict[str, Any]]:
    """--limit 时按 24 桶均衡分层抽样，保证快速冒烟测试仍覆盖各桶。"""
    if limit is None or limit <= 0 or limit >= len(frames):
        return list(frames)
    by_bucket: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in frames:
        by_bucket[(str(r["setup"]), str(r["color"]), int(r["digit"]))].append(r)
    for b in by_bucket:
        by_bucket[b].sort(key=record_sort_key)
        rng = np.random.default_rng(stable_seed(seed, "limit_sample", b))
        perm = rng.permutation(len(by_bucket[b]))
        by_bucket[b] = [by_bucket[b][int(i)] for i in perm]
    buckets = [b for b in ALL_BUCKETS if b in by_bucket] + [b for b in sorted(by_bucket) if b not in ALL_BUCKETS]
    picked: List[Dict[str, Any]] = []
    idx = {b: 0 for b in buckets}
    while len(picked) < limit:
        progressed = False
        for b in buckets:
            if len(picked) >= limit:
                break
            if idx[b] < len(by_bucket[b]):
                picked.append(by_bucket[b][idx[b]])
                idx[b] += 1
                progressed = True
        if not progressed:
            break
    picked.sort(key=record_sort_key)
    return picked


# ---------------------------------------------------------------------------
# QA 拼图与统计报告
# ---------------------------------------------------------------------------

def _select_grid_records(
    records: List[Dict[str, Any]],
    predicate: Any,
    n: int,
    seed: int,
    key: str,
) -> List[Dict[str, Any]]:
    """跨机位/跨颜色确定性抽样，覆盖 6 个 (setup,color) 组合。"""
    eligible = [r for r in records if predicate(r)]
    if not eligible:
        return []
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        groups[(str(r["setup"]), str(r["color"]))].append(r)
    combo_order = [(s, c) for s in SETUP_ORDER for c in COLOR_ORDER]
    shuffled_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for combo in combo_order:
        lst = sorted(groups.get(combo, []), key=record_sort_key)
        if not lst:
            continue
        rng = np.random.default_rng(stable_seed(seed, key, "shuffle", combo[0], combo[1]))
        perm = rng.permutation(len(lst))
        shuffled_groups[combo] = [lst[int(i)] for i in perm]
    picked: List[Dict[str, Any]] = []
    used: Set[str] = set()
    pointers = {c: 0 for c in shuffled_groups}
    combos = list(shuffled_groups.keys())
    while len(picked) < n and combos:
        progressed = False
        for combo in combos:
            if len(picked) >= n:
                break
            lst = shuffled_groups[combo]
            while pointers[combo] < len(lst) and str(lst[pointers[combo]]["frame_id"]) in used:
                pointers[combo] += 1
            if pointers[combo] < len(lst):
                rec = lst[pointers[combo]]
                pointers[combo] += 1
                picked.append(rec)
                used.add(str(rec["frame_id"]))
                progressed = True
        if not progressed:
            break
    return picked


def _make_grid_cell(
    bgr: np.ndarray,
    rec: Dict[str, Any],
    cell_w: int,
    cell_h: int,
) -> np.ndarray:
    H, W = bgr.shape[:2]
    target = frame_target_bbox(rec, W, H)
    x0, y0, x1, y1 = compute_crop_rect(
        target, W, H, pad_frac=0.32, min_pad=22.0, target_aspect=cell_w / float(cell_h)
    )
    crop = bgr[y0:y1, x0:x1]
    canvas = cv2.resize(crop, (cell_w, cell_h), interpolation=cv2.INTER_CUBIC)
    sx = cell_w / float(max(1, crop.shape[1]))
    sy = cell_h / float(max(1, crop.shape[0]))
    draw_instances_overlay(
        canvas, rec["instances"], (x0, y0), sx, sy, (x0, y0, x1, y1),
        point_radius=max(4, int(round(2.2 * min(sx, sy)))),
        line_thickness=max(1, int(round(min(sx, sy) / 1.8))),
        font_scale=0.5,
    )
    return canvas


def build_qa_grid(
    records: List[Dict[str, Any]],
    keyframes_dir: Path,
    out_path: Path,
    predicate: Any,
    rows: int,
    cols: int,
    seed: int,
    key: str,
    cell_w: int = 640,
    cell_h: int = 440,
    bar_h: int = 64,
) -> Dict[str, Any]:
    n_cells = rows * cols
    selected = _select_grid_records(records, predicate, n_cells, seed, key)
    total_h = rows * (cell_h + bar_h)
    total_w = cols * cell_w
    grid = np.full((total_h, total_w, 3), 24, dtype=np.uint8)
    placed: List[str] = []
    for i in range(n_cells):
        r = i // cols
        c = i % cols
        y0 = r * (cell_h + bar_h)
        x0 = c * cell_w
        if i < len(selected):
            rec = selected[i]
            img_path = keyframes_dir / str(rec["image_path"])
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is not None:
                cell = _make_grid_cell(bgr, rec, cell_w, cell_h)
                grid[y0:y0 + cell_h, x0:x0 + cell_w] = cell
            else:
                cv2.rectangle(grid, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (60, 20, 20), -1)
                _put_text_outline(grid, "LOAD ERROR", (x0 + 12, y0 + 34), 0.8, (255, 180, 180), 2)
            # 标签栏
            cv2.rectangle(grid, (x0, y0 + cell_h), (x0 + cell_w - 1, y0 + cell_h + bar_h - 1), (0, 0, 0), -1)
            line1 = (
                f"{rec['frame_id']} | {rec['setup']} {rec['color']} d{int(rec['digit'])} | "
                f"tier={rec['tier']} inst={rec['n_instances']}"
            )
            avg_list = [inst.get("avg_rmse_px") for inst in rec["instances"] if inst.get("avg_rmse_px") is not None]
            max_list = [inst.get("max_rmse_px") for inst in rec["instances"] if inst.get("max_rmse_px") is not None]
            line2 = (
                f"avg_rmse={np.mean(avg_list):.3f} max_rmse={max(max_list):.3f}"
                if avg_list and max_list else "avg_rmse=-"
            )
            if rec.get("has_unlabeled_salient_fg"):
                line2 += f" | unlabeled_fg={rec.get('uncovered_salient_pixels')}px"
            if rec["instances"]:
                r0 = rec["instances"][0].get("reasons") or []
                if r0:
                    line2 += " | " + ",".join(str(x) for x in r0)[:70]
            _put_text_outline(grid, line1, (x0 + 8, y0 + cell_h + 22), 0.48, (255, 255, 255), 1)
            _put_text_outline(grid, line2, (x0 + 8, y0 + cell_h + 47), 0.44, (255, 214, 102), 1)
            placed.append(str(rec["frame_id"]))
        else:
            cv2.rectangle(grid, (x0, y0), (x0 + cell_w - 1, y0 + cell_h + bar_h - 1), (48, 48, 48), -1)
            _put_text_outline(grid, "no qualifying sample", (x0 + 16, y0 + 40), 0.7, (160, 160, 160), 2)
        cv2.rectangle(grid, (x0, y0), (x0 + cell_w - 1, y0 + cell_h + bar_h - 1), (90, 90, 90), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"QA 拼图编码失败: {out_path}")
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, out_path)
    return {"path": out_path.name, "grid": f"{rows}x{cols}", "cell_size": [cell_w, cell_h + bar_h],
            "n_cells": n_cells, "n_filled": len(placed), "frame_ids": placed}


def _percentile_dict(vals: Sequence[float], pcts: Sequence[float]) -> Dict[str, Any]:
    if len(vals) == 0:
        out = {"count": 0}
        for p in pcts:
            out[f"p{int(p)}"] = None
        return out
    arr = np.asarray(vals, dtype=np.float64)
    out = {"count": int(len(arr))}
    for p in pcts:
        out[f"p{int(p)}"] = round(float(np.percentile(arr, p)), 4)
    return out


def compute_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    tier_counts = Counter(str(r["tier"]) for r in records)
    dual_frames = sum(1 for r in records if int(r["n_instances"]) >= 2)
    unlabeled_frames = sum(1 for r in records if bool(r["has_unlabeled_salient_fg"]))
    inst_total = sum(int(r["n_instances"]) for r in records)
    inst_tier = Counter()
    for r in records:
        for inst in r["instances"]:
            inst_tier[str(inst["tier"])] += 1
    silver_insts = [inst for r in records for inst in r["instances"] if inst["tier"] == "silver"]
    valid_insts = [inst for r in records for inst in r["instances"] if inst.get("quad_valid")]
    silver_edge_rmses: List[float] = []
    for inst in silver_insts:
        for en in EDGE_NAMES:
            rv = inst.get("edges", {}).get(en, {}).get("rmse_px")
            if rv is not None:
                silver_edge_rmses.append(float(rv))
    all_valid_edge_rmses: List[float] = []
    for inst in valid_insts:
        for en in EDGE_NAMES:
            rv = inst.get("edges", {}).get(en, {}).get("rmse_px")
            if rv is not None:
                all_valid_edge_rmses.append(float(rv))
    silver_w = [float(inst["apparent_w"]) for inst in silver_insts if inst.get("apparent_w") is not None]
    silver_h = [float(inst["apparent_h"]) for inst in silver_insts if inst.get("apparent_h") is not None]
    silver_aspect = [float(inst["aspect_wh"]) for inst in silver_insts if inst.get("aspect_wh") is not None]
    if not silver_w:
        silver_w = [float(inst["apparent_w"]) for inst in valid_insts if inst.get("apparent_w") is not None]
        silver_h = [float(inst["apparent_h"]) for inst in valid_insts if inst.get("apparent_h") is not None]
        silver_aspect = [float(inst["aspect_wh"]) for inst in valid_insts if inst.get("aspect_wh") is not None]
        width_source = "valid_instances_fallback"
    else:
        width_source = "silver_instances"
    w_pct = _percentile_dict(silver_w, [10, 50, 90])
    h_pct = _percentile_dict(silver_h, [10, 50, 90])
    a_pct = _percentile_dict(silver_aspect, [10, 50, 90])
    return {
        "frames": n,
        "frames_silver": int(tier_counts.get("silver", 0)),
        "frames_review": int(tier_counts.get("review", 0)),
        "frames_ignore": int(tier_counts.get("ignore", 0)),
        "silver_pass_rate": round(tier_counts.get("silver", 0) / n, 4) if n else 0.0,
        "review_ignore_rate": round((tier_counts.get("review", 0) + tier_counts.get("ignore", 0)) / n, 4) if n else 0.0,
        "dual_plate_frames": int(dual_frames),
        "has_unlabeled_salient_fg_frames": int(unlabeled_frames),
        "instances_total": int(inst_total),
        "instances_silver": int(inst_tier.get("silver", 0)),
        "instances_review": int(inst_tier.get("review", 0)),
        "instances_ignore": int(inst_tier.get("ignore", 0)),
        "edge_rmse_px_silver_instances": _percentile_dict(silver_edge_rmses, [50, 90, 95]),
        "edge_rmse_px_all_valid_instances": _percentile_dict(all_valid_edge_rmses, [50, 90, 95]),
        "apparent_width_px": {**w_pct, "source": width_source},
        "apparent_height_px": h_pct,
        "aspect_wh": a_pct,
    }


def render_report_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    mode = report["mode"]
    lines.append("# RoboMaster 装甲板 4 点预标 Bootstrap 质检报告")
    lines.append("")
    lines.append(f"- 工具版本: `{report['tool_version']}`")
    lines.append(
        f"- 运行模式: only_gold={mode['only_gold']}, limit={mode['limit']}, workers={mode['workers']}, seed={mode['seed']}"
    )
    lines.append(f"- Keyframes 目录: `{report['keyframes_dir']}`")
    lines.append(f"- 输出目录: `{report['out_dir']}`")
    lines.append("")
    ov = report["overall"]
    lines.append("## 1. 总体统计")
    lines.append("")
    lines.append(f"- 处理帧数: **{ov['frames']}**")
    lines.append(
        f"- 整帧分级: silver=**{ov['frames_silver']}** ({ov['silver_pass_rate']*100:.1f}%), "
        f"review={ov['frames_review']}, ignore={ov['frames_ignore']} "
        f"(review+ignore={ov['review_ignore_rate']*100:.1f}%)"
    )
    lines.append(
        f"- 实例数: total={ov['instances_total']}, silver={ov['instances_silver']}, "
        f"review={ov['instances_review']}, ignore={ov['instances_ignore']}"
    )
    lines.append(f"- 双板同框帧数 (n_instances>=2): **{ov['dual_plate_frames']}**")
    lines.append(f"- has_unlabeled_salient_fg 帧数: **{ov['has_unlabeled_salient_fg_frames']}**")
    r = ov["edge_rmse_px_silver_instances"]
    lines.append(
        f"- 四边残差 RMSE (silver 实例, px): P50={r.get('p50')}, P90={r.get('p90')}, P95={r.get('p95')} (edges={r.get('count')})"
    )
    w = ov["apparent_width_px"]
    h = ov["apparent_height_px"]
    lines.append(
        f"- 表观像素宽分布 (px, {w.get('source')}): P10={w.get('p10')}, P50={w.get('p50')}, P90={w.get('p90')}; "
        f"高: P10={h.get('p10')}, P50={h.get('p50')}, P90={h.get('p90')}"
    )
    lines.append("")

    if report.get("hard_slice"):
        lines.append("## 2. Gold 困难切片对比")
        lines.append("")
        lines.append("| 切片 | 帧数 | silver 帧 | silver 通过率 | dual 帧 | unlabeled_fg 帧 | 四边 RMSE P50/P90/P95 (px) | 表观宽 P50 (px) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for key in ("hard", "easy"):
            s = report["hard_slice"].get(key)
            if not s:
                continue
            rr = s["edge_rmse_px_silver_instances"]
            lines.append(
                f"| {key} | {s['frames']} | {s['frames_silver']} | {s['silver_pass_rate']*100:.1f}% | "
                f"{s['dual_plate_frames']} | {s['has_unlabeled_salient_fg_frames']} | "
                f"{rr.get('p50')}/{rr.get('p90')}/{rr.get('p95')} | {s['apparent_width_px'].get('p50')} |"
            )
        lines.append("")

    lines.append("## 3. 按机位配置 (setup) 统计")
    lines.append("")
    lines.append("| Setup | 帧数 | silver 帧 | silver 通过率 | review | ignore | review+ignore 比例 | 双板帧 | unlabeled_fg 帧 | RMSE P50/P90/P95 (px) | 表观宽 P10/P50/P90 | 表观高 P10/P50/P90 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in SETUP_ORDER:
        st = report["by_setup"].get(s)
        if not st:
            continue
        rr = st["edge_rmse_px_silver_instances"]
        ww = st["apparent_width_px"]
        hh = st["apparent_height_px"]
        lines.append(
            f"| `{s}` | {st['frames']} | {st['frames_silver']} | {st['silver_pass_rate']*100:.1f}% | "
            f"{st['frames_review']} | {st['frames_ignore']} | {st['review_ignore_rate']*100:.1f}% | "
            f"{st['dual_plate_frames']} | {st['has_unlabeled_salient_fg_frames']} | "
            f"{rr.get('p50')}/{rr.get('p90')}/{rr.get('p95')} | "
            f"{ww.get('p10')}/{ww.get('p50')}/{ww.get('p90')} | {hh.get('p10')}/{hh.get('p50')}/{hh.get('p90')} |"
        )
    lines.append("")

    lines.append("## 4. 按 24 桶统计")
    lines.append("")
    lines.append("| 桶 | 帧数 | silver | silver 通过率 | review | ignore | review+ignore | 双板帧 | unlabeled_fg | RMSE P50/P90/P95 (px) | 表观宽 P50 | 表观高 P50 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for bucket in ALL_BUCKETS:
        bkey = bucket_key_str(bucket)
        st = report["by_bucket"].get(bkey)
        if not st:
            continue
        rr = st["edge_rmse_px_silver_instances"]
        lines.append(
            f"| `{bkey}` | {st['frames']} | {st['frames_silver']} | {st['silver_pass_rate']*100:.1f}% | "
            f"{st['frames_review']} | {st['frames_ignore']} | {st['review_ignore_rate']*100:.1f}% | "
            f"{st['dual_plate_frames']} | {st['has_unlabeled_salient_fg_frames']} | "
            f"{rr.get('p50')}/{rr.get('p90')}/{rr.get('p95')} | "
            f"{st['apparent_width_px'].get('p50')} | {st['apparent_height_px'].get('p50')} |"
        )
    lines.append("")

    lines.append("## 5. 标签分级标准与输出")
    lines.append("")
    lines.append("### 三级标签 (tier)")
    lines.append("- **silver**：4 条边均拟合成功且内点/覆盖率达标；4 边平均与最大 RMSE <= `max(1.5px, 0.025 * apparent_w)`；"
                 "严格凸四边形且顺时针绕序（4 角归一化叉积 > 0.15）；左侧边向下且与 (0,+1) 夹角 <= 45°，上边 dx > 0；"
                 "表观 w/h >= 0.55；边框内点阵发光能量有效；无未解释显著前景。")
    lines.append("- **review**：存在可用 4 点四边形预标，但单边拟合弱/残差超标/极端侧视 (w/h<0.55)/双板极近粘连/存在未解释显著前景。")
    lines.append("- **ignore**：无有效 4 点四边形（如拟合失败/几何校验失败）。画面存在显著红/蓝前景但未产出有效四点时标记 "
                 "`has_unlabeled_salient_fg=true`，训练时走 Ignore Mask，**绝不作为空背景负样本**。")
    lines.append("")
    lines.append("### 输出文件")
    lines.append(f"- `{report['outputs']['annotations_jsonl']}`：每帧全量结构化记录（{report['outputs']['annotations_frames']} 帧）")
    lines.append(
        f"- `{report['outputs']['yolo_dir']}/`：YOLO-Pose 4 点标签（仅 silver 帧，共 {report['outputs']['yolo_label_files']} 个文件；"
        "每行 `cls cx cy bw bh x0 y0 v0 x1 y1 v1 x2 y2 v2 x3 y3 v3`，cls 0=red/1=blue，v=2）"
    )
    lines.append(
        f"- `{report['outputs']['gold_review_dir']}/`：Gold 人工复核包 "
        f"(LabelMe JSON={report['outputs']['gold_labelme_files']} 个，3x 裁剪叠加图={report['outputs']['gold_crop_files']} 张；"
        "有效四点使用 RANSAC 虚拟交点 P0..P3，拟合失败候选使用候选 bbox 4 点占位并标记 `unverified_bbox=true`，仅用于人工定位)"
    )
    for name, g in report["qa_grids"].items():
        lines.append(f"- `{name}.jpg`：{g['grid']} 拼图，填入 {g['n_filled']}/{g['n_cells']} 格，帧列表={', '.join(g['frame_ids'][:8])}"
                     + ("..." if len(g['frame_ids']) > 8 else ""))
    lines.append("")
    lines.append("## 6. 方法要点")
    lines.append("")
    lines.append("- 区域分割使用外围光晕色差（红方 R-G & R-B，蓝方 B-R & B-G），严格剔除无彩晕的黄/白顶部血条灯带。")
    lines.append("- 按视频从 manifest 抽样 8 帧估计静态背景光晕掩膜（出现频率 >= 70%），抑制塑料筐/桶/背景灯等静止彩色干扰。")
    lines.append("- 几何中心脊定位在主通道（红 R / 蓝 B）上沿切向 1D 平滑后取法向半高宽质心，避免黄白芯灯珠中心凹坑；"
                 "仅采样每边中段 60%，显式避开 45° 斜切角与顶部干扰。")
    lines.append("- 每边独立 RANSAC + 加权 Huber-IRLS 正交直线拟合；最终四点由 4 条延长直线的虚拟交点得到，"
                 "绝不使用 `minAreaRect`/`approxPolyDP` 顶点。")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    default_workers = min(8, os.cpu_count() or 1)
    p = argparse.ArgumentParser(
        description="RoboMaster 点阵装甲板：离线 RANSAC 虚拟直线中心脊交点预标与质检工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--keyframes-dir", type=Path, default=Path("outputs/keyframes"),
                   help="关键帧目录（含 manifest.jsonl、frames/、splits/）")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/bootstrap_labels"),
                   help="输出目录（bootstrap_annotations.jsonl、labels_silver_stage1/、gold_review/、qa_*_grid.jpg 等）")
    p.add_argument("--only-gold", action="store_true",
                   help="仅处理 splits/gold_seed_candidates.json 中的 Gold 候选帧（默认 500 张）")
    p.add_argument("--limit", type=int, default=0,
                   help="仅处理前 N 帧（按 24 桶均衡分层抽样；0 表示不限制）")
    p.add_argument("--workers", type=int, default=default_workers, help="多进程 worker 数")
    p.add_argument("--seed", type=int, default=42, help="随机种子（限制抽样/QA 拼图抽样）")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.workers <= 0:
            raise RuntimeError("--workers 必须 >= 1")
        if args.limit < 0:
            raise RuntimeError("--limit 必须 >= 0")
        keyframes_dir = args.keyframes_dir.resolve()
        out_dir = args.out_dir.resolve()
        if not keyframes_dir.is_dir():
            raise RuntimeError(f"keyframes 目录不存在: {keyframes_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)

        frames, manifest_by_video, gold_ids = load_input_frames(keyframes_dir, args.only_gold)
        frames = sample_frames_limit(frames, args.limit if args.limit > 0 else None, args.seed)
        if not frames:
            raise RuntimeError("没有待处理帧（--only-gold / manifest 为空）")
        print(f"[input] 待处理帧数={len(frames)} (only_gold={args.only_gold}, limit={args.limit}, seed={args.seed})", flush=True)

        needed_videos = {str(r.get("video_key", "")) for r in frames}
        static_paths = ensure_static_masks(needed_videos, manifest_by_video, keyframes_dir, out_dir, args.workers)

        tasks: List[Dict[str, Any]] = []
        for r in frames:
            image_rel = str(r["image_path"])
            vk = str(r.get("video_key", ""))
            tasks.append({
                "frame_id": str(r["frame_id"]),
                "image_path_abs": str((keyframes_dir / image_rel).resolve()),
                "image_path_rel": image_rel,
                "source_video": r.get("source_video"),
                "setup": str(r["setup"]),
                "color": str(r["color"]),
                "digit": int(r["digit"]),
                "video_id": str(r.get("video_id", "")),
                "video_key": vk,
                "frame_idx": int(r.get("frame_idx", 0)),
                "timestamp_sec": r.get("timestamp_sec"),
                "motion_score": r.get("motion_score"),
                "blur_score": r.get("blur_score"),
                "is_gold": bool(r.get("is_gold", False) or str(r["frame_id"]) in gold_ids),
                "is_hard": r.get("is_hard"),
                "video_holdout_split": r.get("video_holdout_split"),
                "seed": int(args.seed),
                "static_mask_path": static_paths.get(vk),
                "out_dir": str(out_dir),
            })

        workers = max(1, min(int(args.workers), len(tasks)))
        print(f"[process] 帧分析开始：{len(tasks)} 帧，workers={workers} ...", flush=True)
        t_all = time.time()
        results = run_parallel_tasks(_process_frame_worker, tasks, workers, label="frame")
        records = [r["record"] for r in results]
        records.sort(key=record_sort_key)
        elapsed = time.time() - t_all

        # 1) 全量结构化记录
        ann_path = out_dir / "bootstrap_annotations.jsonl"
        atomic_write_text(
            ann_path,
            "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records),
        )

        # 2) 统计报告
        overall = compute_stats(records)
        by_setup: Dict[str, Any] = {}
        for s in SETUP_ORDER:
            rs = [r for r in records if r["setup"] == s]
            if rs:
                by_setup[s] = compute_stats(rs)
        by_bucket: Dict[str, Any] = {}
        for s in SETUP_ORDER:
            for c in COLOR_ORDER:
                for d in DIGIT_ORDER:
                    bkey = bucket_key_str((s, c, d))
                    rs = [r for r in records if r["setup"] == s and r["color"] == c and int(r["digit"]) == d]
                    if rs:
                        by_bucket[bkey] = {
                            "setup": s, "color": c, "digit": d, **compute_stats(rs),
                        }
        hard_slice = None
        if any(r.get("is_hard") is not None for r in records):
            hard_recs = [r for r in records if r.get("is_hard") is True]
            easy_recs = [r for r in records if r.get("is_hard") is False]
            hard_slice = {}
            if hard_recs:
                hard_slice["hard"] = compute_stats(hard_recs)
            if easy_recs:
                hard_slice["easy"] = compute_stats(easy_recs)

        # 3) QA 拼图
        qa_silver = build_qa_grid(
            records, keyframes_dir, out_dir / "qa_silver_grid.jpg",
            predicate=lambda r: r["tier"] == "silver", rows=4, cols=4, seed=args.seed, key="qa_silver",
        )
        qa_review = build_qa_grid(
            records, keyframes_dir, out_dir / "qa_review_grid.jpg",
            predicate=lambda r: r["tier"] in ("review", "ignore"), rows=4, cols=4, seed=args.seed, key="qa_review",
        )
        qa_dual = build_qa_grid(
            records, keyframes_dir, out_dir / "qa_dual_plate_grid.jpg",
            predicate=lambda r: int(r["n_instances"]) >= 2, rows=2, cols=4, seed=args.seed, key="qa_dual",
        )

        # 4) Gold review manifest
        gold_recs = [r for r in records if r.get("gold_labelme_path")]
        if gold_recs:
            gold_manifest_path = out_dir / "gold_review" / "gold_review_manifest.json"
            gold_manifest = {
                "count": len(gold_recs),
                "frames": [
                    {
                        "frame_id": r["frame_id"],
                        "setup": r["setup"], "color": r["color"], "digit": r["digit"],
                        "video_holdout_split": r.get("video_holdout_split"),
                        "is_hard": r.get("is_hard"),
                        "tier": r["tier"],
                        "has_unlabeled_salient_fg": r["has_unlabeled_salient_fg"],
                        "n_instances": r["n_instances"],
                        "n_valid_quads": r["n_valid_quads"],
                        "labelme_json": r["gold_labelme_path"],
                        "crop_3x": r["gold_crop_path"],
                        "instances": [
                            {
                                "instance_id": inst["instance_id"],
                                "label": inst["label"],
                                "tier": inst["tier"],
                                "quad_px": inst.get("quad_px"),
                                "avg_rmse_px": inst.get("avg_rmse_px"),
                                "max_rmse_px": inst.get("max_rmse_px"),
                                "quality_score": inst.get("quality_score"),
                                "reasons": inst.get("reasons", []),
                            }
                            for inst in r["instances"]
                        ],
                    }
                    for r in sorted(gold_recs, key=record_sort_key)
                ],
            }
            write_json_atomic(gold_manifest_path, gold_manifest)

        yolo_files = len(list((out_dir / "labels_silver_stage1").glob("*.txt"))) if (out_dir / "labels_silver_stage1").is_dir() else 0
        lm_files = len(list((out_dir / "gold_review" / "labelme").glob("*.json"))) if (out_dir / "gold_review" / "labelme").is_dir() else 0
        crop_files = len(list((out_dir / "gold_review" / "crops").glob("*_zoom3x.jpg"))) if (out_dir / "gold_review" / "crops").is_dir() else 0
        report = {
            "tool_version": TOOL_VERSION,
            "mode": {
                "only_gold": bool(args.only_gold),
                "limit": int(args.limit),
                "workers": int(args.workers),
                "seed": int(args.seed),
                "frames_processed": len(records),
                "wall_time_sec": round(elapsed, 2),
            },
            "keyframes_dir": str(keyframes_dir),
            "out_dir": str(out_dir),
            "overall": overall,
            "hard_slice": hard_slice,
            "by_setup": by_setup,
            "by_bucket": by_bucket,
            "qa_grids": {
                "qa_silver_grid": qa_silver,
                "qa_review_grid": qa_review,
                "qa_dual_plate_grid": qa_dual,
            },
            "outputs": {
                "annotations_jsonl": "bootstrap_annotations.jsonl",
                "annotations_frames": len(records),
                "yolo_dir": "labels_silver_stage1",
                "yolo_label_files": yolo_files,
                "gold_review_dir": "gold_review",
                "gold_labelme_files": lm_files,
                "gold_crop_files": crop_files,
                "gold_review_manifest": "gold_review/gold_review_manifest.json" if gold_recs else None,
            },
            "algorithm": {
                "halo_metric_version": HALO_METRIC_VERSION,
                "halo_red": {"R-G>=": HALO_RED_MIN_RG, "R-B>=": HALO_RED_MIN_RB, "R>=": HALO_RED_MIN_R},
                "halo_blue": {"B-R>=": HALO_BLUE_MIN_BR, "B-G>=": HALO_BLUE_MIN_BG, "B>=": HALO_BLUE_MIN_B},
                "static_mask": {"frames": STATIC_MASK_FRAMES, "threshold": STATIC_MASK_THRESHOLD,
                                "close_k": STATIC_MASK_CLOSE_K, "dilate_k": STATIC_MASK_DILATE_K},
                "edge_middle_fraction": EDGE_U_FRAC,
                "ransac_iters": RANSAC_ITERS,
                "irls_huber_delta": IRLS_HUBER_DELTA,
                "min_corner_sin": MIN_CORNER_SIN,
                "min_aspect_wh": MIN_ASPECT_WH,
                "silver_rmse_threshold": "max(1.5px, 0.025 * apparent_w)",
                "silver_glow_fraction_min": SILVER_GLOW_FRACTION_MIN,
                "silver_glow_p95_min": SILVER_GLOW_P95_MIN,
                "unlabeled_salient_min_px": UNLABELED_SALIENT_MIN_PX,
                "quality_score_weights": {"rmse": 0.40, "coverage": 0.20, "inlier_ratio": 0.15, "aspect": 0.10, "glow": 0.15},
            },
        }
        write_json_atomic(out_dir / "bootstrap_report.json", report)
        atomic_write_text(out_dir / "bootstrap_report.md", render_report_md(report))

        print(
            f"[done] 帧数={len(records)}, silver={overall['frames_silver']} "
            f"({overall['silver_pass_rate']*100:.1f}%), review={overall['frames_review']}, "
            f"ignore={overall['frames_ignore']}, dual={overall['dual_plate_frames']}, "
            f"unlabeled_fg={overall['has_unlabeled_salient_fg_frames']}；"
            f"RMSE P50/P90/P95={overall['edge_rmse_px_silver_instances'].get('p50')}/"
            f"{overall['edge_rmse_px_silver_instances'].get('p90')}/"
            f"{overall['edge_rmse_px_silver_instances'].get('p95')} px",
            flush=True,
        )
        print(
            f"[done] 输出 -> {out_dir}：bootstrap_annotations.jsonl / bootstrap_report.json|md / "
            f"labels_silver_stage1({yolo_files}) / gold_review(labelme={lm_files}, crops={crop_files}) / "
            f"qa_silver_grid({qa_silver['n_filled']}/16) qa_review_grid({qa_review['n_filled']}/16) "
            f"qa_dual_plate_grid({qa_dual['n_filled']}/8)；用时 {elapsed:.1f}s",
            flush=True,
        )
        return 0
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
