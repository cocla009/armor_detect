#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RoboMaster 新款点阵屏幕装甲板数据工程脚本
==========================================

模块 A：解码环境严格探测 + 视频编码 / ISP 域体检（dataset_audit.json / .md）
模块 B：运动自适应关键帧抽取（绝不过滤模糊帧）+ 24 桶配额均衡 + 多进程 / 断点续跑
模块 C：严防数据泄漏的多维划分（video_holdout / loco_holdout_5m / lodo_holdout_digit4 /
        gold_seed_candidates）
模块 D：自动化完整性断言校验 + 4x4 目视自检拼图（preview_grid.jpg）

典型用法：
    # 仅做体检（不抽帧）
    python tools/prepare_keyframes.py --data-dir data --out-dir keyframes --audit-only
    # 全流程（默认 6000 帧，8 进程，固定随机种子 42）
    python tools/prepare_keyframes.py --data-dir data --out-dir keyframes \
        --target-frames 6000 --workers 8 --seed 42
    # 断点续跑：重复执行上面命令即可（已扫描的缓存与可读图片会自动跳过）
    # 仅基于已有 manifest.jsonl 重建划分 / 校验 / 拼图
    python tools/prepare_keyframes.py --out-dir keyframes --splits-only

依赖（见 requirements.txt）：
    必需：numpy、Pillow
    推荐解码后端：av（PyAV，自带 FFmpeg）与 opencv-python-headless
    可选后备解码后端：decord、系统 ffmpeg/ffprobe
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

TOOL_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# 全局常量：弱标签映射 / 桶顺序 / 运动度量超参
# ---------------------------------------------------------------------------

SETUP_ORDER: Tuple[str, ...] = ("f15_d5m_flat", "f24_d2m_top", "f24_d3m_flat")
COLOR_ORDER: Tuple[str, ...] = ("red", "blue")
DIGIT_ORDER: Tuple[int, ...] = (1, 3, 4, 7)
ALL_BUCKETS: Tuple[Tuple[str, str, int], ...] = tuple(
    (s, c, d) for s in SETUP_ORDER for c in COLOR_ORDER for d in DIGIT_ORDER
)

SETUP_RAW_DESCRIPTIONS: Dict[str, str] = {
    "f15_d5m_flat": "焦距15mm、距离≈5m、相机高度≈60cm平视",
    "f24_d2m_top": "焦距24mm、距离≈2m、相机高度≈90cm俯拍",
    "f24_d3m_flat": "焦距24mm、距离≈3m、相机高度≈60cm平视",
}
# (焦距 mm, 距离 m) -> setup 短 ID
SETUP_FOCAL_DIST_MAP: Dict[Tuple[int, int], str] = {
    (15, 5): "f15_d5m_flat",
    (24, 2): "f24_d2m_top",
    (24, 3): "f24_d3m_flat",
}
COLOR_DIR_MAP: Dict[str, str] = {"红方": "red", "蓝方": "blue"}

# 运动分数度量版本与参数（修改度量公式时需递增版本号以失效旧缓存）
MOTION_METRIC_VERSION = "rgb_gray_absdiff_plus_redblue_mask_v1"
MOTION_NORM_FPS = 30.0          # 将相邻帧变化归一化到“每 1/30 s”的度量口径
MOTION_MASK_WEIGHT = 0.5 * 255.0  # 红/蓝高亮掩膜翻转比例折算到 0-255 灰度尺度
SCAN_SMALL_WIDTH = 256          # 运动分析降采样宽度（高度按宽高比取偶数）

REQUIRED_MANIFEST_FIELDS: Tuple[str, ...] = (
    "frame_id", "image_path", "source_video", "frame_idx", "timestamp_sec",
    "setup", "color", "digit", "width", "height", "motion_score", "blur_score",
)


# ---------------------------------------------------------------------------
# 异常与通用工具
# ---------------------------------------------------------------------------

class PrepareError(RuntimeError):
    """通用可预期错误（参数 / 数据布局 / 处理失败）。"""


class DecoderUnavailableError(RuntimeError):
    """当前环境没有可用视频解码后端。"""


class ValidationError(RuntimeError):
    """模块 D 完整性断言校验失败。"""


def bucket_key_str(bucket: Tuple[str, str, int]) -> str:
    return f"{bucket[0]}|{bucket[1]}|d{bucket[2]}"


def make_video_key(setup: str, color: str, digit: int, video_id: str) -> str:
    return f"{setup}_{color}_d{digit}_v{video_id}"


def make_frame_id(setup: str, color: str, digit: int, video_id: str, frame_idx: int) -> str:
    return f"{setup}_{color}_d{digit}_v{video_id}_f{int(frame_idx):06d}"


def natural_key(text: str) -> Tuple[Tuple[int, Any], ...]:
    """自然排序 key（数字段按整数比较，避免 '10' < '2'）。"""
    parts = re.split(r"(\d+)", str(text))
    out: List[Tuple[int, Any]] = []
    for p in parts:
        if p == "":
            continue
        if p.isdigit():
            out.append((0, int(p)))
        else:
            out.append((1, p.lower()))
    return tuple(out)


def stable_seed(*parts: Any) -> int:
    """与 Python 进程 hash 盐无关的稳定 64-bit 种子。"""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def stable_rng(*parts: Any) -> random.Random:
    return random.Random(stable_seed(*parts))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj: Any) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, text)


def _try_load_json(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 可选依赖懒加载（av / cv2 / decord / PIL）
# ---------------------------------------------------------------------------

_CV2_MODULE: Any = None
_CV2_CHECKED = False


def _get_cv2() -> Any:
    """返回 cv2 模块或 None（不强制依赖 OpenCV）。"""
    global _CV2_MODULE, _CV2_CHECKED
    if not _CV2_CHECKED:
        _CV2_CHECKED = True
        try:
            import cv2 as _cv2  # type: ignore
            _CV2_MODULE = _cv2
        except Exception:
            _CV2_MODULE = None
    return _CV2_MODULE


# ---------------------------------------------------------------------------
# 弱标签解析与目录发现
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VideoRecord:
    path: Path            # 绝对路径
    rel_path: str         # 相对 data_dir 的 POSIX 路径
    setup: str
    color: str
    digit: int
    video_id: str
    video_key: str

    @property
    def bucket(self) -> Tuple[str, str, int]:
        return (self.setup, self.color, self.digit)


def parse_setup_dir(name: str) -> str:
    """把机位配置中文目录名解析为英文短 ID。"""
    focal_m = re.search(r"(\d+(?:\.\d+)?)\s*mm", name, flags=re.IGNORECASE)
    dist_m = re.search(r"距离\s*[≈~=＝]?\s*(\d+(?:\.\d+)?)\s*m", name)
    if not focal_m or not dist_m:
        raise PrepareError(
            f"无法解析机位配置目录名: {name!r}（期望包含 '焦距Nmm' 与 '距离≈Nm'）"
        )
    focal = int(round(float(focal_m.group(1))))
    dist = int(round(float(dist_m.group(1))))
    setup = SETUP_FOCAL_DIST_MAP.get((focal, dist))
    if setup is None:
        raise PrepareError(
            f"未知机位配置: 焦距={focal}mm, 距离={dist}m（目录 {name!r}）；"
            f"受支持的 (焦距, 距离): {sorted(SETUP_FOCAL_DIST_MAP.keys())}"
        )
    return setup


def discover_videos(data_dir: Path) -> List[VideoRecord]:
    """扫描 data_dir 下的 <机位配置>/<红方|蓝方>/<N号>/<视频>.mp4 并解析弱标签。"""
    if not data_dir.is_dir():
        raise PrepareError(f"数据目录不存在或不是目录: {data_dir}")
    files = [p for p in data_dir.rglob("*.mp4") if p.is_file()]
    if not files:
        raise PrepareError(
            f"在 {data_dir} 下未找到任何 .mp4 视频；请检查 --data-dir 是否正确。"
        )
    files.sort(key=lambda p: natural_key(p.relative_to(data_dir).as_posix()))

    records: List[VideoRecord] = []
    seen_keys: Dict[str, Path] = {}
    for p in files:
        rel = p.relative_to(data_dir)
        parts = rel.parts
        if len(parts) != 4:
            raise PrepareError(
                f"视频目录层级不符合 <机位配置>/<红方|蓝方>/<N号>/<视频>.mp4: {rel.as_posix()}"
            )
        setup_dir, color_dir, digit_dir, _fname = parts
        setup = parse_setup_dir(setup_dir)
        color = COLOR_DIR_MAP.get(color_dir)
        if color is None:
            raise PrepareError(
                f"无法识别阵营目录 {color_dir!r}（期望 '红方' 或 '蓝方'）: {rel.as_posix()}"
            )
        dm = re.fullmatch(r"(\d+)\s*号", digit_dir)
        if not dm or int(dm.group(1)) not in DIGIT_ORDER:
            raise PrepareError(
                f"无法识别数字目录 {digit_dir!r}（期望 '1号'/'3号'/'4号'/'7号'）: {rel.as_posix()}"
            )
        digit = int(dm.group(1))
        video_id = p.stem
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", video_id):
            raise PrepareError(f"视频文件名包含不支持的字符（无法用于全局唯一命名）: {p.name!r}")
        vkey = make_video_key(setup, color, digit, video_id)
        if vkey in seen_keys:
            raise PrepareError(
                f"video_key 冲突: {vkey} 同时对应 {seen_keys[vkey]} 与 {p}"
            )
        seen_keys[vkey] = p
        records.append(VideoRecord(
            path=p.resolve(),
            rel_path=rel.as_posix(),
            setup=setup,
            color=color,
            digit=digit,
            video_id=video_id,
            video_key=vkey,
        ))
    return records


# ---------------------------------------------------------------------------
# 模块 A：视频解码后端抽象与严格探测
# ---------------------------------------------------------------------------

@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    nb_frames: int
    nb_frames_source: str          # container / estimated / counted
    duration_sec: float
    codec: str                     # 归一化显示名，如 "HEVC (H.265)"
    codec_raw: str
    profile: Optional[str]
    pix_fmt: Optional[str]
    bit_rate_bps: Optional[int]
    file_size_bytes: int


@dataclass
class ProbeAttempt:
    backend: str
    ok: bool
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


def normalize_codec_name(raw: Optional[str]) -> str:
    if not raw:
        return "unknown"
    r = raw.strip().lower()
    table = {
        "hevc": "HEVC (H.265)",
        "h265": "HEVC (H.265)",
        "h264": "H.264 (AVC)",
        "avc1": "H.264 (AVC)",
        "av1": "AV1",
        "vp9": "VP9",
        "vp09": "VP9",
        "mjpeg": "MJPEG",
        "mpeg4": "MPEG-4",
    }
    return table.get(r, raw)


def analyze_pixel_format(pix_fmt: Optional[str]) -> Dict[str, Any]:
    """显式检查像素格式与色度半采样（4:2:0）情况。"""
    if not pix_fmt:
        return {
            "pix_fmt": "unknown",
            "chroma_subsampling": "unknown",
            "is_chroma_half_sampled": None,
            "is_yuv420p_family": None,
            "bit_depth": None,
        }
    pf = str(pix_fmt).strip().lower()
    bit_depth = 8
    if pf.startswith(("yuv", "yuva")):
        # 例如 yuv420p(8-bit) / yuv420p10le(10-bit) / yuv420p12le(12-bit)
        mb = re.search(r"p(\d+)(?:le|be)?$", pf)
        if mb and int(mb.group(1)) in (9, 10, 12, 14, 16):
            bit_depth = int(mb.group(1))
    elif pf.startswith("p0"):
        # 例如 p010le / p012le / p016le
        mb = re.match(r"p0(\d+)", pf)
        if mb and int(mb.group(1)) in (10, 12, 16):
            bit_depth = int(mb.group(1))
    elif pf.startswith(("p10", "p12", "p16")):
        bit_depth = int(pf[1:3])
    elif not pf.startswith(("nv", "uyvy", "yuyv", "yvyu", "vuy")):
        mb = re.search(r"(10|12|14|16)(?:le|be)?$", pf)
        if mb:
            bit_depth = int(mb.group(1))
    chroma = "unknown"
    half: Optional[bool] = None
    if pf.startswith(("gray", "mono")):
        chroma, half = "none", False
    elif any(tok in pf for tok in ("420", "nv12", "nv21", "p010", "p012", "p016")):
        chroma, half = "4:2:0", True
    elif any(tok in pf for tok in ("422", "nv16", "yuyv", "yvyu", "uyvy")):
        chroma, half = "4:2:2", False
    elif "444" in pf or pf.startswith(("rgb", "bgr", "gbr", "argb", "abgr", "bgra", "rgba")):
        chroma, half = "4:4:4", False
    elif "411" in pf:
        chroma, half = "4:1:1", True
    is_yuv420p_family = bool(chroma == "4:2:0" and pf.startswith("yuv"))
    return {
        "pix_fmt": pix_fmt,
        "chroma_subsampling": chroma,
        "is_chroma_half_sampled": half,
        "is_yuv420p_family": is_yuv420p_family,
        "bit_depth": bit_depth,
    }


def normalize_fps_value(fps: float) -> float:
    """把容器报告的近似帧率（如 120.1004 / 60.0741）归一到标称帧率（120.0 / 60.0）。"""
    if not math.isfinite(fps) or fps <= 0:
        return float(fps)
    nearest = round(fps)
    if nearest > 0 and abs(fps - nearest) / float(nearest) <= 0.0025:
        return float(nearest)
    return round(float(fps), 2)


def _parse_fps_fraction(value: Optional[str]) -> float:
    if not value:
        return 0.0
    try:
        s = str(value)
        if "/" in s:
            a, b = s.split("/", 1)
            b_f = float(b)
            return float(a) / b_f if b_f != 0 else 0.0
        return float(s)
    except Exception:
        return 0.0


def _run_ffprobe_optional(path: Path, ffprobe_bin: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """若系统存在 ffprobe，则返回 {'stream':..., 'format':...}；否则 None。"""
    exe = ffprobe_bin or shutil.which("ffprobe")
    if not exe:
        return None
    cmd = [
        exe, "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,"
        "nb_frames,duration,bit_rate:format=duration,bit_rate,size",
        "-of", "json", str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            return None
        data = json.loads(res.stdout or "{}")
        streams = data.get("streams") or []
        if not streams:
            return None
        return {"stream": streams[0], "format": data.get("format", {})}
    except Exception:
        return None


class BaseBackend:
    """视频解码后端统一接口。

    iter_frames 约定：
      - 按解码顺序产出 (frame_idx, timestamp_sec, rgb_uint8[H,W,3])；
      - indices 非 None 时只对选中索引做转换/产出（但仍按顺序解码）；
      - resize 非 None 时产出降采样 RGB（用于扫描阶段），否则产出原始全分辨率 RGB。
    """

    name: str = "base"

    def read_info(self, path: Path) -> VideoInfo:  # pragma: no cover - interface
        raise NotImplementedError

    def iter_frames(
        self,
        path: Path,
        indices: Optional[Set[int]] = None,
        resize: Optional[Tuple[int, int]] = None,
        threads: int = 1,
    ) -> Iterator[Tuple[int, float, np.ndarray]]:  # pragma: no cover - interface
        raise NotImplementedError


class PyAVBackend(BaseBackend):
    name = "pyav"

    def __init__(self) -> None:
        try:
            import av  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(f"无法导入 PyAV(av): {type(e).__name__}: {e}") from e
        self.av = av

    def read_info(self, path: Path) -> VideoInfo:
        c = self.av.open(str(path))
        try:
            if not c.streams.video:
                raise RuntimeError("容器中没有视频流")
            s = c.streams.video[0]
            cc = s.codec_context
            fps = float(s.average_rate) if s.average_rate else 0.0
            if fps <= 0 and getattr(s, "guessed_rate", None):
                fps = float(s.guessed_rate)
            if fps <= 0:
                fps = 30.0
            nb = int(s.frames) if s.frames else 0
            nb_source = "container" if nb > 0 else "estimated"
            dur = 0.0
            if c.duration is not None and c.duration > 0:
                dur = float(c.duration) / 1_000_000.0
            elif s.duration is not None and s.time_base is not None:
                dur = float(s.duration * s.time_base)
            if nb <= 0 and dur > 0:
                nb = max(1, int(round(dur * fps)))
            if dur <= 0 and nb > 0:
                dur = nb / fps
            bit_rate = int(c.bit_rate) if c.bit_rate else (int(s.bit_rate) if s.bit_rate else None)
            size_bytes = path.stat().st_size
            if not bit_rate and dur > 0:
                bit_rate = int(size_bytes * 8 / dur)
            pix_fmt = cc.pix_fmt
            codec_raw = cc.name or "unknown"
            profile = str(cc.profile) if cc.profile is not None else None
            return VideoInfo(
                width=int(cc.width), height=int(cc.height), fps=fps,
                nb_frames=int(nb), nb_frames_source=nb_source, duration_sec=float(dur),
                codec=normalize_codec_name(codec_raw), codec_raw=codec_raw,
                profile=profile, pix_fmt=pix_fmt, bit_rate_bps=bit_rate,
                file_size_bytes=int(size_bytes),
            )
        finally:
            c.close()

    def iter_frames(
        self,
        path: Path,
        indices: Optional[Set[int]] = None,
        resize: Optional[Tuple[int, int]] = None,
        threads: int = 1,
    ) -> Iterator[Tuple[int, float, np.ndarray]]:
        if indices is not None and len(indices) == 0:
            return
        max_idx = max(indices) if indices is not None else None
        c = self.av.open(str(path))
        try:
            if not c.streams.video:
                raise RuntimeError(f"容器中没有视频流: {path}")
            s = c.streams.video[0]
            cc = s.codec_context
            cc.thread_type = "AUTO"
            cc.thread_count = max(1, int(threads))
            fps = float(s.average_rate) if s.average_rate else 30.0
            idx = 0
            for frame in c.decode(s):
                if indices is None or idx in indices:
                    t = frame.time
                    if t is None or not math.isfinite(float(t)):
                        t = idx / fps if fps > 0 else 0.0
                    if resize is not None:
                        vf = frame.reformat(width=int(resize[0]), height=int(resize[1]), format="rgb24")
                        arr = vf.to_ndarray()
                    else:
                        arr = frame.to_ndarray(format="rgb24")
                    yield idx, float(t), arr
                idx += 1
                if max_idx is not None and idx > max_idx:
                    break
        finally:
            c.close()


class Cv2Backend(BaseBackend):
    name = "cv2"

    def __init__(self) -> None:
        try:
            import cv2  # type: ignore
        except Exception as e:
            raise RuntimeError(f"无法导入 OpenCV(cv2): {type(e).__name__}: {e}") from e
        self.cv2 = cv2

    def read_info(self, path: Path) -> VideoInfo:
        cv2 = self.cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"cv2.VideoCapture 无法打开: {path}")
        try:
            width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            nb = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            fourcc_i = int(cap.get(cv2.CAP_PROP_FOURCC))
        finally:
            cap.release()
        fourcc = "".join(chr((fourcc_i >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ") if fourcc_i else ""
        probe = _run_ffprobe_optional(path)
        stream = probe["stream"] if probe else {}
        fmt = probe["format"] if probe else {}
        pix_fmt = stream.get("pix_fmt")
        codec_raw = stream.get("codec_name") or fourcc.lower() or "unknown"
        profile = stream.get("profile")
        nb_probe = int(stream.get("nb_frames") or 0)
        nb_source = "container"
        if nb_probe > 0:
            nb = nb_probe
        elif nb <= 0:
            nb_source = "estimated"
        dur = float(fmt.get("duration") or stream.get("duration") or 0.0)
        if dur <= 0 and nb > 0:
            dur = nb / fps
        if nb <= 0 and dur > 0:
            nb = max(1, int(round(dur * fps)))
            nb_source = "estimated"
        bit_rate = int(fmt.get("bit_rate") or stream.get("bit_rate") or 0) or None
        size_bytes = path.stat().st_size
        if not bit_rate and dur > 0:
            bit_rate = int(size_bytes * 8 / dur)
        return VideoInfo(
            width=width, height=height, fps=fps, nb_frames=int(nb),
            nb_frames_source=nb_source, duration_sec=float(dur),
            codec=normalize_codec_name(codec_raw), codec_raw=str(codec_raw),
            profile=str(profile) if profile is not None else None,
            pix_fmt=pix_fmt, bit_rate_bps=bit_rate, file_size_bytes=int(size_bytes),
        )

    def iter_frames(
        self,
        path: Path,
        indices: Optional[Set[int]] = None,
        resize: Optional[Tuple[int, int]] = None,
        threads: int = 1,
    ) -> Iterator[Tuple[int, float, np.ndarray]]:
        if indices is not None and len(indices) == 0:
            return
        cv2 = self.cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"cv2.VideoCapture 无法打开: {path}")
        max_idx = max(indices) if indices is not None else None
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                if indices is None or idx in indices:
                    if resize is not None:
                        small = cv2.resize(bgr, (int(resize[0]), int(resize[1])), interpolation=cv2.INTER_AREA)
                        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    else:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    yield idx, idx / fps, rgb
                idx += 1
                if max_idx is not None and idx > max_idx:
                    break
        finally:
            cap.release()


def _resize_rgb_fallback(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    cv2 = _get_cv2()
    if cv2 is not None:
        return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    from PIL import Image  # type: ignore
    return np.asarray(Image.fromarray(rgb).resize((width, height), Image.BILINEAR))


class DecordBackend(BaseBackend):
    name = "decord"

    def __init__(self) -> None:
        try:
            import decord  # type: ignore
        except Exception as e:
            raise RuntimeError(f"无法导入 decord: {type(e).__name__}: {e}") from e
        self.decord = decord

    def read_info(self, path: Path) -> VideoInfo:
        vr = self.decord.VideoReader(str(path), ctx=self.decord.cpu(0))
        nb = int(len(vr))
        if nb <= 0:
            raise RuntimeError(f"decord 读到的帧数为 0: {path}")
        fps = float(vr.get_avg_fps()) or 30.0
        first = vr[0].asnumpy()
        height, width = int(first.shape[0]), int(first.shape[1])
        probe = _run_ffprobe_optional(path)
        stream = probe["stream"] if probe else {}
        fmt = probe["format"] if probe else {}
        pix_fmt = stream.get("pix_fmt")
        codec_raw = stream.get("codec_name") or "unknown"
        profile = stream.get("profile")
        dur = float(fmt.get("duration") or stream.get("duration") or nb / fps)
        bit_rate = int(fmt.get("bit_rate") or stream.get("bit_rate") or 0) or None
        size_bytes = path.stat().st_size
        if not bit_rate and dur > 0:
            bit_rate = int(size_bytes * 8 / dur)
        return VideoInfo(
            width=width, height=height, fps=fps, nb_frames=nb,
            nb_frames_source="counted", duration_sec=float(dur),
            codec=normalize_codec_name(codec_raw), codec_raw=str(codec_raw),
            profile=str(profile) if profile is not None else None,
            pix_fmt=pix_fmt, bit_rate_bps=bit_rate, file_size_bytes=int(size_bytes),
        )

    def iter_frames(
        self,
        path: Path,
        indices: Optional[Set[int]] = None,
        resize: Optional[Tuple[int, int]] = None,
        threads: int = 1,
    ) -> Iterator[Tuple[int, float, np.ndarray]]:
        if indices is not None and len(indices) == 0:
            return
        vr = self.decord.VideoReader(str(path), ctx=self.decord.cpu(0))
        fps = float(vr.get_avg_fps()) or 30.0
        total = int(len(vr))
        if indices is None:
            order: Iterable[int] = range(total)
        else:
            order = sorted(i for i in indices if 0 <= i < total)
        for idx in order:
            arr = vr[int(idx)].asnumpy()
            if arr.ndim != 3 or arr.shape[2] < 3:
                raise RuntimeError(f"decord 返回非法帧形状: {arr.shape}")
            arr = arr[:, :, :3]
            if resize is not None and (arr.shape[1] != resize[0] or arr.shape[0] != resize[1]):
                arr = _resize_rgb_fallback(arr, int(resize[0]), int(resize[1]))
            yield int(idx), int(idx) / fps, arr


class FFmpegBackend(BaseBackend):
    """ffmpeg/ffprobe 命令行后备后端（无 Python 解码库时可用）。"""

    name = "ffmpeg"

    def __init__(self) -> None:
        self.ffmpeg = shutil.which("ffmpeg")
        self.ffprobe = shutil.which("ffprobe")
        if not self.ffmpeg:
            raise RuntimeError("未在 PATH 中找到 ffmpeg 可执行文件")
        if not self.ffprobe:
            raise RuntimeError("未在 PATH 中找到 ffprobe 可执行文件")

    def read_info(self, path: Path) -> VideoInfo:
        probe = _run_ffprobe_optional(path, self.ffprobe)
        if not probe:
            raise RuntimeError(f"ffprobe 无法读取视频信息: {path}")
        stream = probe["stream"]
        fmt = probe["format"]
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        fps = _parse_fps_fraction(stream.get("avg_frame_rate")) or _parse_fps_fraction(stream.get("r_frame_rate")) or 30.0
        nb = int(stream.get("nb_frames") or 0)
        nb_source = "container" if nb > 0 else "estimated"
        dur = float(fmt.get("duration") or stream.get("duration") or 0.0)
        if nb <= 0 and dur > 0:
            nb = max(1, int(round(dur * fps)))
        if dur <= 0 and nb > 0:
            dur = nb / fps
        bit_rate = int(fmt.get("bit_rate") or stream.get("bit_rate") or 0) or None
        size_bytes = path.stat().st_size
        if not bit_rate and dur > 0:
            bit_rate = int(size_bytes * 8 / dur)
        codec_raw = stream.get("codec_name") or "unknown"
        profile = stream.get("profile")
        return VideoInfo(
            width=width, height=height, fps=fps, nb_frames=int(nb),
            nb_frames_source=nb_source, duration_sec=float(dur),
            codec=normalize_codec_name(codec_raw), codec_raw=str(codec_raw),
            profile=str(profile) if profile is not None else None,
            pix_fmt=stream.get("pix_fmt"), bit_rate_bps=bit_rate,
            file_size_bytes=int(size_bytes),
        )

    def iter_frames(
        self,
        path: Path,
        indices: Optional[Set[int]] = None,
        resize: Optional[Tuple[int, int]] = None,
        threads: int = 1,
    ) -> Iterator[Tuple[int, float, np.ndarray]]:
        if indices is not None and len(indices) == 0:
            return
        if resize is not None:
            # 扫描模式：rawvideo 管道按降采样尺寸顺序输出所有帧
            w, h = int(resize[0]), int(resize[1])
            info = self.read_info(path)
            fps = info.fps or 30.0
            cmd = [
                self.ffmpeg, "-v", "error", "-nostdin", "-i", str(path),
                "-map", "0:v:0", "-vf", f"scale={w}:{h}",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
            ]
            frame_bytes = w * h * 3
            max_idx = max(indices) if indices is not None else None
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdout is not None
            idx = 0
            try:
                while True:
                    buf = proc.stdout.read(frame_bytes)
                    if not buf:
                        break
                    if len(buf) < frame_bytes:
                        raise RuntimeError(f"ffmpeg rawvideo 输出被截断（帧 {idx}）")
                    if indices is None or idx in indices:
                        arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
                        yield idx, idx / fps, arr
                    idx += 1
                    if max_idx is not None and idx > max_idx:
                        break
            finally:
                if max_idx is not None and idx > max_idx and proc.poll() is None:
                    proc.kill()
                if proc.stdout:
                    proc.stdout.close()
                stderr_b = proc.stderr.read() if proc.stderr else b""
                proc.wait()
                if proc.returncode not in (0, -9) and not (max_idx is not None and idx > max_idx):
                    raise RuntimeError(f"ffmpeg 解码失败 (rc={proc.returncode}): {stderr_b.decode(errors='ignore')[:500]}")
            return

        # 抽取模式：用 select 滤镜只输出选中帧（按索引升序），避免 4K 全帧经过管道
        if indices is None:
            raise RuntimeError("FFmpegBackend 全分辨率解码必须提供 indices")
        sel = sorted(int(i) for i in indices)
        info = self.read_info(path)
        w, h, fps = info.width, info.height, info.fps or 30.0
        if w <= 0 or h <= 0:
            raise RuntimeError(f"ffprobe 未返回有效分辨率: {path}")
        expr = "+".join(f"eq(n\\,{i})" for i in sel)
        cmd = [
            self.ffmpeg, "-v", "error", "-nostdin", "-i", str(path),
            "-map", "0:v:0", "-vf", f"select={expr}", "-vsync", "0",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ]
        frame_bytes = w * h * 3
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        try:
            for k, idx in enumerate(sel):
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    raise RuntimeError(
                        f"ffmpeg select 输出帧数不足：期望 {len(sel)} 帧，收到 {k} 帧（帧索引 {idx}）"
                    )
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
                yield idx, idx / fps, arr
        finally:
            if proc.stdout:
                proc.stdout.close()
            stderr_b = proc.stderr.read() if proc.stderr else b""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg select 解码失败 (rc={rc}): {stderr_b.decode(errors='ignore')[:500]}")


def make_backend(name: str) -> BaseBackend:
    if name == "pyav":
        return PyAVBackend()
    if name == "cv2":
        return Cv2Backend()
    if name == "decord":
        return DecordBackend()
    if name == "ffmpeg":
        return FFmpegBackend()
    raise PrepareError(f"未知解码后端: {name!r}")


def probe_backend(backend: BaseBackend, sample_video: Path) -> ProbeAttempt:
    """严格探针：必须实际解出有效、非空、非退化的图像帧，且 nb_frames > 0。"""
    details: Dict[str, Any] = {}
    gen: Optional[Iterator[Tuple[int, float, np.ndarray]]] = None
    try:
        info = backend.read_info(sample_video)
        details["info"] = {
            "width": info.width, "height": info.height, "fps": round(info.fps, 4),
            "nb_frames": info.nb_frames, "nb_frames_source": info.nb_frames_source,
            "codec": info.codec, "pix_fmt": info.pix_fmt,
            "duration_sec": round(info.duration_sec, 4),
        }
        if info.nb_frames <= 0:
            return ProbeAttempt(backend.name, False, f"nb_frames={info.nb_frames} <= 0", details)
        if info.width <= 0 or info.height <= 0:
            return ProbeAttempt(backend.name, False, f"分辨率非法: {info.width}x{info.height}", details)
        frames_read = 0
        shapes: List[Tuple[int, ...]] = []
        non_degenerate = False
        gen = backend.iter_frames(sample_video, indices=None, resize=(160, 90), threads=1)
        for _idx, _t, img in gen:
            if (not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[0] <= 0
                    or img.shape[1] <= 0 or img.shape[2] < 3 or img.size == 0):
                return ProbeAttempt(
                    backend.name, False,
                    f"解码帧为空或形状非法: {getattr(img, 'shape', None)}", details,
                )
            frames_read += 1
            shapes.append(tuple(int(x) for x in img.shape))
            if float(img.std()) > 0.0:
                non_degenerate = True
            if frames_read >= 3:
                break
        details["frames_read"] = frames_read
        details["frame_shapes"] = shapes
        details["non_degenerate"] = non_degenerate
        if frames_read == 0:
            return ProbeAttempt(backend.name, False, "解码结果为 0 帧", details)
        if not non_degenerate:
            return ProbeAttempt(backend.name, False, "解码帧像素为常数（疑似空/损坏图像）", details)
        return ProbeAttempt(backend.name, True, f"实际解出 {frames_read} 帧且像素有效", details)
    except Exception as e:
        return ProbeAttempt(backend.name, False, f"{type(e).__name__}: {e}", details)
    finally:
        if gen is not None and hasattr(gen, "close"):
            try:
                gen.close()  # type: ignore[attr-defined]
            except Exception:
                pass


def _decoder_install_guidance(attempts: List[ProbeAttempt]) -> str:
    lines = ["已尝试的视频解码后端探测结果："]
    for att in attempts:
        lines.append(f"  - {att.backend}: {'OK' if att.ok else 'FAILED'} — {att.reason}")
    lines += [
        "",
        "当前 Python 环境缺少可用的视频解码器，无法读取视频帧。",
        "请按以下任一方式安装依赖后重试：",
        "  1) 推荐（PyAV 自带 FFmpeg 动态库，支持 HEVC 8/10-bit）：",
        "       pip install av numpy pillow opencv-python-headless",
        "  2) OpenCV 后备：",
        "       pip install opencv-python-headless",
        "  3) decord 后备：",
        "       pip install decord",
        "  4) 系统 ffmpeg/ffprobe 后备：",
        "       sudo apt-get install -y ffmpeg    # 或 conda install -c conda-forge ffmpeg",
        "",
        f"当前解释器: {sys.executable} (Python {sys.version.split()[0]})",
        "提示：可使用项目虚拟环境（如 .venv/bin/python tools/prepare_keyframes.py ...）。",
    ]
    return "\n".join(lines)


def detect_decoder(sample_video: Path, preferred: str = "auto") -> Tuple[BaseBackend, List[ProbeAttempt]]:
    order = ["pyav", "decord", "cv2", "ffmpeg"] if preferred == "auto" else [preferred]
    attempts: List[ProbeAttempt] = []
    for name in order:
        try:
            backend = make_backend(name)
        except Exception as e:
            attempts.append(ProbeAttempt(name, False, f"初始化失败: {type(e).__name__}: {e}"))
            continue
        att = probe_backend(backend, sample_video)
        attempts.append(att)
        if att.ok:
            return backend, attempts
    raise DecoderUnavailableError(_decoder_install_guidance(attempts))


# ---------------------------------------------------------------------------
# 模块 A：视频编码 / ISP 域体检报告
# ---------------------------------------------------------------------------

def build_audit(
    videos: List[VideoRecord],
    backend: BaseBackend,
    backend_name: str,
    attempts: List[ProbeAttempt],
    data_dir: Path,
) -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for rec in videos:
        try:
            info = backend.read_info(rec.path)
        except Exception as e:
            raise PrepareError(f"读取视频元数据失败: {rec.rel_path}: {type(e).__name__}: {e}") from e
        pf_info = analyze_pixel_format(info.pix_fmt)
        size_mb = info.file_size_bytes / (1024.0 * 1024.0)
        bit_rate_mbps = (info.bit_rate_bps / 1_000_000.0) if info.bit_rate_bps else None
        entry: Dict[str, Any] = {
            "video_key": rec.video_key,
            "source_video": rec.rel_path,
            "setup": rec.setup,
            "color": rec.color,
            "digit": rec.digit,
            "video_id": rec.video_id,
            "width": info.width,
            "height": info.height,
            "fps": normalize_fps_value(info.fps),
            "fps_raw": round(info.fps, 4),
            "nb_frames": info.nb_frames,
            "nb_frames_source": info.nb_frames_source,
            "duration_sec": round(info.duration_sec, 4),
            "size_mb": round(size_mb, 4),
            "codec": info.codec,
            "codec_raw": info.codec_raw,
            "profile": info.profile,
            "pix_fmt": pf_info["pix_fmt"],
            "chroma_subsampling": pf_info["chroma_subsampling"],
            "is_chroma_half_sampled": pf_info["is_chroma_half_sampled"],
            "is_yuv420p_family": pf_info["is_yuv420p_family"],
            "bit_depth": pf_info["bit_depth"],
            "bit_rate_bps": info.bit_rate_bps,
            "bit_rate_mbps": round(bit_rate_mbps, 4) if bit_rate_mbps is not None else None,
        }
        entries.append(entry)
        if info.pix_fmt is None:
            warnings.append(f"{rec.video_key}: 当前解码后端无法获取像素格式(pix_fmt=unknown)，建议安装 PyAV/ffprobe 复核色度采样。")
        elif pf_info["is_chroma_half_sampled"] is False:
            warnings.append(f"{rec.video_key}: 像素格式 {info.pix_fmt} 非 4:2:0 色度半采样。")
        if info.nb_frames_source == "estimated":
            warnings.append(f"{rec.video_key}: 容器未提供 nb_frames，已按时长×FPS 估算。")

    # 按 (setup, color, digit) 桶汇总
    buckets: Dict[str, Any] = {}
    for bucket in ALL_BUCKETS:
        bkey = bucket_key_str(bucket)
        vs = [e for e in entries if (e["setup"], e["color"], e["digit"]) == bucket]
        buckets[bkey] = {
            "setup": bucket[0], "color": bucket[1], "digit": bucket[2],
            "video_count": len(vs),
            "total_frames": int(sum(v["nb_frames"] for v in vs)),
            "total_duration_sec": round(float(sum(v["duration_sec"] for v in vs)), 4),
            "total_size_mb": round(float(sum(v["size_mb"] for v in vs)), 4),
            "videos": [v["video_key"] for v in vs],
        }

    setups: Dict[str, Any] = {}
    for s in SETUP_ORDER:
        vs = [e for e in entries if e["setup"] == s]
        raw_dirs = sorted({videos[i].rel_path.split("/")[0] for i, e in enumerate(entries)
                           if e["setup"] == s})
        setups[s] = {
            "setup": s,
            "raw_dir_description": SETUP_RAW_DESCRIPTIONS[s],
            "raw_dir_names": raw_dirs,
            "video_count": len(vs),
            "total_frames": int(sum(v["nb_frames"] for v in vs)),
            "total_duration_sec": round(float(sum(v["duration_sec"] for v in vs)), 4),
            "total_size_mb": round(float(sum(v["size_mb"] for v in vs)), 4),
            "resolutions": sorted({f"{v['width']}x{v['height']}" for v in vs}),
            "fps_values": sorted({v["fps"] for v in vs}),
            "pix_fmts": sorted({str(v["pix_fmt"]) for v in vs}),
            "codecs": sorted({v["codec"] for v in vs}),
        }

    # 编码域汇总
    enc_counter: Counter = Counter()
    enc_frames: Counter = Counter()
    for e in entries:
        key = (
            e["codec"], str(e["profile"]), str(e["pix_fmt"]),
            str(e["bit_depth"]), str(e["chroma_subsampling"]),
            str(e["is_chroma_half_sampled"]), str(e["fps"]),
        )
        enc_counter[key] += 1
        enc_frames[key] += e["nb_frames"]
    encoding_breakdown = [
        {
            "codec": k[0], "profile": k[1], "pix_fmt": k[2], "bit_depth": k[3],
            "chroma_subsampling": k[4],
            "is_chroma_half_sampled": None if k[5] == "None" else (k[5] == "True"),
            "fps": float(k[6]), "video_count": enc_counter[k],
            "total_frames": int(enc_frames[k]),
        }
        for k in sorted(enc_counter.keys())
    ]

    pix_fmt_counts = Counter(str(e["pix_fmt"]) for e in entries)
    half_flags = [e["is_chroma_half_sampled"] for e in entries]
    n_half_true = sum(1 for f in half_flags if f is True)
    n_half_unknown = sum(1 for f in half_flags if f is None)
    n_half_false = sum(1 for f in half_flags if f is False)
    bit_depth_counts = Counter(str(e["bit_depth"]) for e in entries)
    fps_counts = Counter(str(e["fps"]) for e in entries)
    codec_counts = Counter(e["codec"] for e in entries)

    isp_notes: List[str] = []
    if n_half_true == len(entries):
        isp_notes.append(
            f"全部 {len(entries)} 个视频均为 4:2:0 色度半采样（is_chroma_half_sampled=true，"
            f"像素格式分布: {dict(pix_fmt_counts)}），色度平面分辨率只有亮度的 1/4，"
            "会削弱点阵屏 2-3px 细边框的色差空间分辨率。"
        )
    elif n_half_true > 0:
        isp_notes.append(
            f"色度半采样检查: {n_half_true}/{len(entries)} 个视频为 4:2:0 半采样，"
            f"{n_half_false} 个非半采样，{n_half_unknown} 个未知。"
        )
    if len(pix_fmt_counts) > 1:
        isp_notes.append(
            "存在多像素格式混合: "
            + ", ".join(f"{k}×{v}" for k, v in sorted(pix_fmt_counts.items()))
            + "；8-bit 与 10-bit 解码输出的位深/取整、色域转换路径不同，属于编码/ISP 域差，"
              "训练与评测需注意域一致性（建议明确统一到 8-bit RGB 输出域）。"
        )
    if len(fps_counts) > 1:
        isp_notes.append(
            "帧率混合: " + ", ".join(f"{k}fps×{v}" for k, v in sorted(fps_counts.items()))
            + "；本脚本运动分数已归一化到每 1/30s 的变化量，保证不同帧率下阈值口径一致。"
        )
    resolutions = sorted({f"{e['width']}x{e['height']}" for e in entries})
    isp_notes.append(
        f"分辨率: {', '.join(resolutions)}；编码器: "
        + ", ".join(f"{k}×{v}" for k, v in sorted(codec_counts.items()))
        + "。MP4 录屏经历自动曝光/白平衡/锐化与 YUV420 压缩，与实车工业相机 Bayer→RGB 固定短曝光"
          "存在 ISP 域差，后续应补采少量无损原图序列验证几何/颜色一致性。"
    )
    if n_half_unknown > 0:
        isp_notes.append(
            f"有 {n_half_unknown} 个视频的像素格式未知（当前后端无法报告 pix_fmt），"
            "无法确认色度半采样；请安装 PyAV 或系统 ffprobe 后重新体检。"
        )

    total_frames = int(sum(e["nb_frames"] for e in entries))
    total_duration = float(sum(e["duration_sec"] for e in entries))
    total_size_mb = float(sum(e["size_mb"] for e in entries))
    audit: Dict[str, Any] = {
        "tool_version": TOOL_VERSION,
        "data_dir": str(data_dir),
        "decoder_backend": backend_name,
        "decoder_probe_attempts": [
            {"backend": a.backend, "ok": a.ok, "reason": a.reason, "details": a.details}
            for a in attempts
        ],
        "n_videos": len(entries),
        "n_buckets": sum(1 for b in buckets.values() if b["video_count"] > 0),
        "total_frames": total_frames,
        "total_duration_sec": round(total_duration, 4),
        "total_size_mb": round(total_size_mb, 4),
        "encoding_summary": {
            "by_pix_fmt_video_count": dict(sorted(pix_fmt_counts.items())),
            "by_bit_depth_video_count": dict(sorted(bit_depth_counts.items())),
            "by_fps_video_count": dict(sorted(fps_counts.items())),
            "by_codec_video_count": dict(sorted(codec_counts.items())),
            "chroma_half_sampled_video_count": n_half_true,
            "chroma_not_half_sampled_video_count": n_half_false,
            "chroma_unknown_video_count": n_half_unknown,
            "all_chroma_half_sampled": (n_half_true == len(entries)),
            "breakdown": encoding_breakdown,
        },
        "isp_notes": isp_notes,
        "warnings": warnings,
        "setups": setups,
        "buckets": buckets,
        "videos": entries,
    }
    return audit


def render_audit_md(audit: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 数据集体检报告（编码 / ISP 域 / 弱标签）")
    lines.append("")
    lines.append(f"- 数据目录: `{audit['data_dir']}`")
    lines.append(f"- 解码后端: `{audit['decoder_backend']}`")
    lines.append(f"- 视频数: **{audit['n_videos']}**，覆盖桶数: **{audit['n_buckets']}** / 24")
    lines.append(f"- 总帧数: **{audit['total_frames']}**，总时长: **{audit['total_duration_sec']:.1f} s**，总体积: **{audit['total_size_mb']:.1f} MB**")
    lines.append(f"- 工具版本: {audit['tool_version']}")
    lines.append("")

    lines.append("## 1. 解码后端探测")
    lines.append("")
    lines.append("| 后端 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    for a in audit["decoder_probe_attempts"]:
        lines.append(f"| {a['backend']} | {'通过' if a['ok'] else '失败'} | {a['reason']} |")
    lines.append("")

    lines.append("## 2. 像素格式与色度半采样检查")
    lines.append("")
    enc = audit["encoding_summary"]
    lines.append("| 像素格式 | 视频数 |")
    lines.append("|---|---|")
    for k, v in enc["by_pix_fmt_video_count"].items():
        lines.append(f"| `{k}` | {v} |")
    lines.append("")
    lines.append(
        f"- 4:2:0 色度半采样视频数: **{enc['chroma_half_sampled_video_count']}** / {audit['n_videos']}"
        f"（非半采样: {enc['chroma_not_half_sampled_video_count']}，未知: {enc['chroma_unknown_video_count']}）"
    )
    lines.append(f"- 位深分布: {enc['by_bit_depth_video_count']}")
    lines.append(f"- 帧率分布: {enc['by_fps_video_count']}")
    lines.append(f"- 编码器分布: {enc['by_codec_video_count']}")
    lines.append("")
    lines.append("| 编码器 | Profile | 像素格式 | 位深 | 色度采样 | 半采样 | FPS | 视频数 | 总帧数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for b in enc["breakdown"]:
        half_txt = "是" if b["is_chroma_half_sampled"] else ("否" if b["is_chroma_half_sampled"] is False else "未知")
        lines.append(
            f"| {b['codec']} | {b['profile']} | `{b['pix_fmt']}` | {b['bit_depth']} | "
            f"{b['chroma_subsampling']} | {half_txt} | {b['fps']} | {b['video_count']} | {b['total_frames']} |"
        )
    lines.append("")

    lines.append("## 3. ISP 域差说明")
    lines.append("")
    for note in audit["isp_notes"]:
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## 4. 按机位配置汇总")
    lines.append("")
    lines.append("| Setup | 原始目录说明 | 视频数 | 总帧数 | 时长(s) | 分辨率 | FPS | 像素格式 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in SETUP_ORDER:
        info = audit["setups"].get(s)
        if not info:
            continue
        lines.append(
            f"| `{s}` | {info['raw_dir_description']} | {info['video_count']} | {info['total_frames']} | "
            f"{info['total_duration_sec']:.1f} | {', '.join(info['resolutions'])} | "
            f"{', '.join(str(x) for x in info['fps_values'])} | {', '.join(info['pix_fmts'])} |"
        )
    lines.append("")

    lines.append("## 5. 按 (setup, color, digit) 24 桶汇总")
    lines.append("")
    lines.append("| 桶 | 视频数 | 总帧数 | 时长(s) | 体积(MB) | 视频列表 |")
    lines.append("|---|---|---|---|---|---|")
    for bucket in ALL_BUCKETS:
        b = audit["buckets"][bucket_key_str(bucket)]
        if b["video_count"] == 0:
            lines.append(f"| `{bucket_key_str(bucket)}` | 0 | 0 | 0.0 | 0.0 | - |")
        else:
            lines.append(
                f"| `{bucket_key_str(bucket)}` | {b['video_count']} | {b['total_frames']} | "
                f"{b['total_duration_sec']:.1f} | {b['total_size_mb']:.1f} | {', '.join(b['videos'])} |"
            )
    lines.append("")

    lines.append("## 6. 逐视频明细")
    lines.append("")
    lines.append("| video_key | 分辨率 | FPS | 帧数 | 时长(s) | 体积(MB) | 编码 | Profile | 像素格式 | 色度 | 半采样 | 位深 | 码率(Mbps) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for e in audit["videos"]:
        half_txt = "是" if e["is_chroma_half_sampled"] else ("否" if e["is_chroma_half_sampled"] is False else "未知")
        lines.append(
            f"| `{e['video_key']}` | {e['width']}x{e['height']} | {e['fps']} | {e['nb_frames']} | "
            f"{e['duration_sec']:.2f} | {e['size_mb']:.1f} | {e['codec']} | {e['profile']} | "
            f"`{e['pix_fmt']}` | {e['chroma_subsampling']} | {half_txt} | {e['bit_depth']} | "
            f"{e['bit_rate_mbps'] if e['bit_rate_mbps'] is not None else '-'} |"
        )
    lines.append("")

    if audit["warnings"]:
        lines.append("## 7. 警告")
        lines.append("")
        for w in audit["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 模块 B：运动分数与小图像特征
# ---------------------------------------------------------------------------

def _small_features(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """从降采样 RGB 帧提取灰度 + 红/蓝高亮前景掩膜。

    掩膜直接基于 RGB 通道差（红方: R 高且显著高于 G/B；蓝方: B 高且显著高于 R/G），
    不依赖 OpenCV/HSV，保证跨环境度量完全一致。
    """
    ri = rgb[:, :, 0].astype(np.int32)
    gi = rgb[:, :, 1].astype(np.int32)
    bi = rgb[:, :, 2].astype(np.int32)
    gray = ((77 * ri + 150 * gi + 29 * bi) >> 8).astype(np.uint8)
    red = (ri >= 110) & ((ri - gi) >= 40) & ((ri - bi) >= 40)
    blue = (bi >= 80) & ((bi - ri) >= 30) & ((bi - gi) >= 15)
    mask = (red | blue).astype(np.uint8)
    return gray, mask


def _motion_raw(prev_gray: np.ndarray, gray: np.ndarray,
                prev_mask: np.ndarray, mask: np.ndarray) -> float:
    """相邻帧原始变化量 = 灰度平均绝对差 + 权重 × 红/蓝掩膜翻转比例。"""
    d = float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean())
    md = float(np.mean(mask != prev_mask))
    return d + MOTION_MASK_WEIGHT * md


def scan_config_hash(small_w: int, small_h: int) -> str:
    payload = (
        f"{MOTION_METRIC_VERSION}|norm_fps={MOTION_NORM_FPS}|"
        f"mask_weight={MOTION_MASK_WEIGHT}|size={small_w}x{small_h}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _scan_cache_path(out_dir: Path, video_key: str) -> Path:
    return out_dir / "cache" / "scans" / f"{video_key}.npz"


def _load_scan_cache(
    cache_path: Path,
    cfg_hash: str,
    source_size: int,
    source_mtime_ns: int,
) -> Optional[Dict[str, Any]]:
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"].item()))
            times = np.asarray(z["times"], dtype=np.float64)
            motion = np.asarray(z["motion"], dtype=np.float32)
        if meta.get("scan_config_hash") != cfg_hash:
            return None
        if int(meta.get("source_size", -1)) != int(source_size):
            return None
        if int(meta.get("source_mtime_ns", -1)) != int(source_mtime_ns):
            return None
        if len(times) == 0 or len(times) != len(motion) or len(times) != int(meta.get("frame_count", -1)):
            return None
        return {"meta": meta, "times": times, "motion": motion}
    except Exception:
        return None


def _scan_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """多进程扫描任务：解码降采样帧，计算逐帧运动分数并写缓存。"""
    t0 = time.time()
    backend = make_backend(task["backend_name"])
    video_path = Path(task["video_path"])
    small_w = int(task["small_w"])
    small_h = int(task["small_h"])
    threads = int(task.get("threads", 1))
    fps_nominal = float(task.get("fps", 30.0)) or 30.0

    times_list: List[float] = []
    raw_list: List[float] = []
    prev_gray: Optional[np.ndarray] = None
    prev_mask: Optional[np.ndarray] = None
    n = 0
    for idx, t, img in backend.iter_frames(
        video_path, indices=None, resize=(small_w, small_h), threads=threads
    ):
        if idx != n:
            raise RuntimeError(f"{task['video_key']}: 帧索引不连续 (expected {n}, got {idx})")
        if img.shape[0] != small_h or img.shape[1] != small_w:
            raise RuntimeError(
                f"{task['video_key']}: 降采样帧尺寸不符 (got {img.shape[1]}x{img.shape[0]}, expected {small_w}x{small_h})"
            )
        gray, mask = _small_features(img)
        if n == 0:
            raw_val = 0.0
        else:
            assert prev_gray is not None and prev_mask is not None
            raw_val = _motion_raw(prev_gray, gray, prev_mask, mask)
        raw_list.append(raw_val)
        times_list.append(float(t))
        prev_gray, prev_mask = gray, mask
        n += 1

    if n == 0:
        raise RuntimeError(f"{task['video_key']}: 解码得到 0 帧 ({video_path})")

    times = np.asarray(times_list, dtype=np.float64)
    raw = np.asarray(raw_list, dtype=np.float64)
    synthetic = False
    if (not np.all(np.isfinite(times))) or (n > 1 and np.any(np.diff(times) <= 0.0)):
        # PTS 缺失/回退/重复时，退回基于名义 FPS 的合成时间轴
        times = np.arange(n, dtype=np.float64) / fps_nominal
        synthetic = True
    motion = np.zeros(n, dtype=np.float32)
    if n > 1:
        dt = np.diff(times)
        dt = np.clip(dt, 1e-4, 1.0)
        motion[1:] = (raw[1:] * (1.0 / MOTION_NORM_FPS) / dt).astype(np.float32)
    if not np.all(np.isfinite(motion)):
        raise RuntimeError(f"{task['video_key']}: 运动分数出现非有限值")

    expected_frames = int(task.get("expected_frames", 0))
    meta = {
        "video_key": task["video_key"],
        "frame_count": int(n),
        "fps": float(task.get("fps", 0.0)),
        "expected_nb_frames": expected_frames,
        "nb_frames_mismatch": bool(expected_frames > 0 and expected_frames != n),
        "timestamps_synthetic": synthetic,
        "scan_config_hash": task["scan_config_hash"],
        "source_size": int(task["source_size"]),
        "source_mtime_ns": int(task["source_mtime_ns"]),
        "small_w": small_w,
        "small_h": small_h,
        "motion_metric_version": MOTION_METRIC_VERSION,
        "motion_mean": round(float(motion.mean()), 6),
        "motion_p90": round(float(np.percentile(motion, 90)), 6),
        "motion_max": round(float(motion.max()), 6),
    }
    cache_path = Path(task["cache_path"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}.npz")
    with open(tmp, "wb") as f:
        np.savez(f, times=times, motion=motion, meta=np.array(json.dumps(meta, ensure_ascii=False)))
    os.replace(tmp, cache_path)
    return {
        "kind": "scan",
        "video_key": task["video_key"],
        "frame_count": int(n),
        "scan_seconds": round(time.time() - t0, 3),
        "mean_motion": meta["motion_mean"],
        "p90_motion": meta["motion_p90"],
        "timestamps_synthetic": synthetic,
        "nb_frames_mismatch": meta["nb_frames_mismatch"],
    }


def run_tasks_parallel(func: Any, tasks: List[Dict[str, Any]], workers: int, label: str) -> List[Dict[str, Any]]:
    """确定性并行执行：结果按任务原始顺序返回；任何 worker 异常直接向上传播。"""
    total = len(tasks)
    results: List[Optional[Dict[str, Any]]] = [None] * total

    def _log(done: int, res: Dict[str, Any]) -> None:
        if res.get("kind") == "scan":
            extra = ""
            if res.get("nb_frames_mismatch"):
                extra += " [WARN nb_frames mismatch]"
            if res.get("timestamps_synthetic"):
                extra += " [WARN synthetic timestamps]"
            print(
                f"[{label} {done}/{total}] {res['video_key']}: frames={res['frame_count']} "
                f"time={res['scan_seconds']:.1f}s mean_motion={res['mean_motion']:.2f}{extra}",
                flush=True,
            )
        else:
            print(
                f"[{label} {done}/{total}] {res['video_key']}: records={len(res['records'])} "
                f"new={res['extracted']} reused={res['reused']} recovered={res['recovered']} "
                f"time={res['seconds']:.1f}s",
                flush=True,
            )

    if workers <= 1 or total <= 1:
        for i, task in enumerate(tasks):
            try:
                res = func(task)
            except Exception as e:
                raise PrepareError(f"[{label}] 任务失败 ({task.get('video_key')}): {type(e).__name__}: {e}") from e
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
        if isinstance(e, PrepareError):
            raise
        raise PrepareError(f"[{label}] 并行任务失败: {type(e).__name__}: {e}") from e
    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# 模块 B：运动自适应选帧（阈值自适应 + 配额均衡）
# ---------------------------------------------------------------------------

def count_min_gap_frames(times: np.ndarray, min_gap: float) -> int:
    """在仅受 min_gap 约束时一条时间轴最多可抽取的帧数（容量）。"""
    last = -math.inf
    cnt = 0
    for t in times.tolist():
        if t - last >= min_gap:
            cnt += 1
            last = t
    return cnt


def greedy_trigger_select(
    motion: np.ndarray,
    times: np.ndarray,
    threshold: float,
    min_gap: float,
    max_gap: float,
) -> Tuple[List[int], int, int]:
    """按规则做确定性触发式选帧。

    规则：距上一选中帧 >= min_gap 才允许采样；若 motion > threshold 或
    距上一选中帧 >= max_gap（首帧 gap=inf 必然触发）则选中。
    返回 (selected_indices, gap_triggered_count, motion_triggered_count)。
    """
    sel: List[int] = []
    n_gap = 0
    n_motion = 0
    last_t = -math.inf
    m = motion
    ts = times
    for i in range(len(ts)):
        t = float(ts[i])
        gap = t - last_t
        if gap < min_gap:
            continue
        if gap >= max_gap:
            sel.append(i)
            n_gap += 1
            last_t = t
        elif float(m[i]) > threshold:
            sel.append(i)
            n_motion += 1
            last_t = t
    return sel, n_gap, n_motion


def select_top_motion_with_min_gap(
    motion: np.ndarray,
    times: np.ndarray,
    quota: int,
    min_gap: float,
) -> List[int]:
    """配额小于 max_gap 锚点数时的兜底：按 motion 降序贪心挑选并保持 min_gap 间距。"""
    import bisect
    n = len(times)
    order = sorted(range(n), key=lambda i: (-float(motion[i]), i))
    acc_times: List[float] = []
    acc_idx: List[int] = []
    for i in order:
        t = float(times[i])
        pos = bisect.bisect_left(acc_times, t)
        ok = True
        if pos > 0 and t - acc_times[pos - 1] < min_gap:
            ok = False
        if ok and pos < len(acc_times) and acc_times[pos] - t < min_gap:
            ok = False
        if ok:
            acc_times.insert(pos, t)
            acc_idx.append(i)
            if len(acc_idx) >= quota:
                break
    acc_idx.sort()
    return acc_idx


@dataclass
class VideoSelection:
    selected_indices: List[int]
    quota: int
    capacity: int
    effective_threshold: Optional[float]
    threshold_mode: str          # adaptive | strict | strict_raised | all_eligible | max_gap_only | quota_top_motion
    gap_triggered: int
    motion_triggered: int
    strict: bool


def _threshold_search(
    motion: np.ndarray,
    times: np.ndarray,
    quota: int,
    min_gap: float,
    max_gap: float,
    low_rank: int,
    strict_mode: bool,
) -> Tuple[List[int], Optional[float], str, int, int]:
    """在排序后的 motion 唯一值上二分搜索阈值，使 greedy 选帧数逼近 quota。"""
    vals = np.unique(motion).tolist()
    nvals = len(vals)
    cache: Dict[int, Tuple[float, List[int], int, int]] = {}

    def eval_rank(r: int) -> Tuple[float, List[int], int, int]:
        if r in cache:
            return cache[r]
        if r < 0:
            T = -math.inf
        elif r >= nvals:
            T = math.inf
        else:
            T = float(vals[r])
        sel, g, m = greedy_trigger_select(motion, times, T, min_gap, max_gap)
        cache[r] = (T, sel, g, m)
        return cache[r]

    def key_of(c: int) -> Tuple[int, int, int]:
        if strict_mode:
            # 严格模式：在不超过 quota 的前提下尽量多选
            if c <= quota:
                return (0, quota - c, c)
            return (1, c - quota, c)
        # 自适应模式：优先不超过配额预算（quota），并在可行解中尽量逼近 quota
        if c <= quota:
            return (0, quota - c, c)
        return (1, c - quota, c)

    lo, hi = low_rank, nvals
    best: Optional[Tuple[Tuple[int, int, int], int]] = None
    evals: List[int] = []
    while lo <= hi:
        mid = (lo + hi) // 2
        _, sel, _, _ = eval_rank(mid)
        evals.append(mid)
        c = len(sel)
        k = key_of(c)
        if best is None or k < best[0]:
            best = (k, mid)
        if c == quota:
            break
        if c > quota:
            lo = mid + 1
        else:
            hi = mid - 1
    # 邻域精修（处理阈值变化时 min_gap/max_gap 交互导致的轻微非单调）
    centers = {best[1] if best else low_rank, lo, hi}
    for center in list(centers):
        for r in range(max(low_rank, center - 4), min(nvals, center + 4) + 1):
            evals.append(r)
    for r in sorted(set(evals)):
        if r < low_rank or r > nvals:
            continue
        T, sel, _, _ = eval_rank(r)
        k = key_of(len(sel))
        if best is None or k < best[0]:
            best = (k, r)
    assert best is not None
    r_best = best[1]
    T, sel, g, m = eval_rank(r_best)
    if T == -math.inf:
        return sel, None, "all_eligible", g, m
    if T == math.inf:
        return sel, None, "max_gap_only", g, m
    return sel, T, ("strict" if strict_mode else "adaptive"), g, m


def select_frames_for_video(
    motion: np.ndarray,
    times: np.ndarray,
    quota: int,
    min_gap: float,
    max_gap: float,
    motion_thresh: float,
    strict: bool = False,
) -> VideoSelection:
    """为单个视频在给定配额下做运动自适应关键帧选择（确定性）。"""
    n = len(times)
    if n == 0:
        return VideoSelection([], 0, 0, None, "empty", 0, 0, strict)
    capacity = count_min_gap_frames(times, min_gap)
    quota = max(0, min(int(quota), capacity))
    if quota <= 0:
        return VideoSelection([], 0, capacity, None, "zero_quota", 0, 0, strict)

    # max_gap 锚点数（阈值 = +inf 时只由 max_gap 触发）
    anchors, anchors_gap, _ = greedy_trigger_select(motion, times, math.inf, min_gap, max_gap)
    if quota < len(anchors):
        sel = select_top_motion_with_min_gap(motion, times, quota, min_gap)
        return VideoSelection(sel, quota, capacity, None, "quota_top_motion", 0, len(sel), strict)

    if strict:
        sel0, g0, m0 = greedy_trigger_select(motion, times, float(motion_thresh), min_gap, max_gap)
        if len(sel0) <= quota:
            return VideoSelection(sel0, quota, capacity, float(motion_thresh), "strict", g0, m0, True)
        # 触发数超出配额：仅向上抬高阈值（仍满足 motion > T_eff >= motion_thresh 语义）
        vals = np.unique(motion)
        low_rank = int(np.searchsorted(vals, float(motion_thresh), side="right"))
        sel, T, _mode, g, m = _threshold_search(
            motion, times, quota, min_gap, max_gap, low_rank=low_rank, strict_mode=True
        )
        if len(sel) > quota:  # 理论上不会发生（anchors <= quota），兜底
            sel = select_top_motion_with_min_gap(motion, times, quota, min_gap)
            return VideoSelection(sel, quota, capacity, None, "quota_top_motion", 0, len(sel), True)
        return VideoSelection(sel, quota, capacity, T, "strict_raised", g, m, True)

    # 默认自适应模式：搜索有效阈值使选帧数逼近配额
    sel, T, mode, g, m = _threshold_search(
        motion, times, quota, min_gap, max_gap, low_rank=-1, strict_mode=False
    )
    return VideoSelection(sel, quota, capacity, T, mode, g, m, False)


def water_fill_quotas(capacities: Dict[Any, int], total: int, seed: int, tag: str) -> Dict[Any, int]:
    """按容量上限做平均水填充分配配额（确定性，余数用稳定随机决定归属）。"""
    keys = list(capacities.keys())
    quotas: Dict[Any, int] = {k: 0 for k in keys}
    remaining = min(int(total), sum(max(0, int(capacities[k])) for k in keys))
    round_idx = 0
    while remaining > 0:
        active = [k for k in keys if quotas[k] < capacities[k]]
        if not active:
            break
        share = remaining / float(len(active))
        capped = [k for k in active if (capacities[k] - quotas[k]) <= share]
        if capped:
            for k in capped:
                give = capacities[k] - quotas[k]
                quotas[k] += give
                remaining -= give
        else:
            rng = stable_rng(seed, tag, "round", round_idx)
            perm = active[:]
            rng.shuffle(perm)
            base = remaining // len(active)
            rem = remaining - base * len(active)
            for i, k in enumerate(perm):
                give = base + (1 if i < rem else 0)
                give = min(give, capacities[k] - quotas[k])
                quotas[k] += give
                remaining -= give
        round_idx += 1
        if round_idx > len(keys) + 8:
            break
    return quotas


def allocate_video_quotas(caps: List[int], quota: int, seed: int, bucket_key: str) -> List[int]:
    """在一组视频内按容量比例（最大余数法）分配配额。"""
    n = len(caps)
    total = int(sum(caps))
    if quota <= 0 or total <= 0 or n == 0:
        return [0] * n
    if quota >= total:
        return [int(c) for c in caps]
    raw = [quota * c / float(total) for c in caps]
    base = [int(math.floor(x)) for x in raw]
    left = int(quota - sum(base))
    tie_order = list(range(n))
    stable_rng(seed, "video_quota", bucket_key).shuffle(tie_order)
    tie_rank = {i: r for r, i in enumerate(tie_order)}
    perm = sorted(range(n), key=lambda i: (-(raw[i] - base[i]), tie_rank[i]))
    for i in perm:
        if left <= 0:
            break
        if base[i] < caps[i]:
            base[i] += 1
            left -= 1
    guard = 0
    while left > 0 and guard < n * 2:
        progressed = False
        for i in perm:
            if left <= 0:
                break
            if base[i] < caps[i]:
                base[i] += 1
                left -= 1
                progressed = True
        if not progressed:
            break
        guard += 1
    return base


def build_selection_plan(
    videos: List[VideoRecord],
    scans: Dict[str, Dict[str, Any]],
    target_frames: int,
    min_gap: float,
    max_gap: float,
    motion_thresh: float,
    strict_threshold: bool,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, VideoSelection]]:
    bucket_videos: Dict[Tuple[str, str, int], List[VideoRecord]] = defaultdict(list)
    for v in videos:
        bucket_videos[v.bucket].append(v)
    for b in bucket_videos:
        bucket_videos[b].sort(key=lambda v: natural_key(v.video_id))

    video_cap: Dict[str, int] = {}
    for v in videos:
        times = scans[v.video_key]["times"]
        video_cap[v.video_key] = count_min_gap_frames(times, min_gap)

    bucket_caps: Dict[Tuple[str, str, int], int] = {}
    for bucket in ALL_BUCKETS:
        bucket_caps[bucket] = int(sum(video_cap[v.video_key] for v in bucket_videos.get(bucket, [])))
    bucket_quotas = water_fill_quotas(bucket_caps, target_frames, seed, tag="bucket_quota")

    plan: Dict[str, Any] = {
        "tool_version": TOOL_VERSION,
        "seed": int(seed),
        "target_frames": int(target_frames),
        "min_gap": float(min_gap),
        "max_gap": float(max_gap),
        "motion_thresh": float(motion_thresh),
        "strict_threshold": bool(strict_threshold),
        "adaptive_threshold": not bool(strict_threshold),
        "total_capacity_min_gap": int(sum(video_cap.values())),
        "total_selected": 0,
        "buckets": {},
        "videos": {},
    }
    selections: Dict[str, VideoSelection] = {}
    for bucket in ALL_BUCKETS:
        bkey = bucket_key_str(bucket)
        vids = bucket_videos.get(bucket, [])
        q = int(bucket_quotas.get(bucket, 0))
        if not vids:
            plan["buckets"][bkey] = {
                "setup": bucket[0], "color": bucket[1], "digit": bucket[2],
                "quota": 0, "capacity": 0, "selected": 0, "videos": [],
            }
            continue
        caps = [video_cap[v.video_key] for v in vids]
        vquota = allocate_video_quotas(caps, q, seed, bkey)
        selected_bucket = 0
        for v, qv in zip(vids, vquota):
            scan = scans[v.video_key]
            sel = select_frames_for_video(
                scan["motion"], scan["times"], int(qv), min_gap, max_gap, motion_thresh,
                strict=strict_threshold,
            )
            selections[v.video_key] = sel
            selected_bucket += len(sel.selected_indices)
            sel_motion = scan["motion"][sel.selected_indices] if sel.selected_indices else np.zeros(1, dtype=np.float32)
            plan["videos"][v.video_key] = {
                "bucket": bkey,
                "setup": v.setup, "color": v.color, "digit": v.digit, "video_id": v.video_id,
                "source_video": v.rel_path,
                "quota": int(qv),
                "capacity": int(video_cap[v.video_key]),
                "selected_count": len(sel.selected_indices),
                "effective_threshold": (round(float(sel.effective_threshold), 6)
                                        if sel.effective_threshold is not None else None),
                "threshold_mode": sel.threshold_mode,
                "gap_triggered": int(sel.gap_triggered),
                "motion_triggered": int(sel.motion_triggered),
                "selected_motion_mean": round(float(sel_motion.mean()), 4),
                "selected_frame_indices": [int(i) for i in sel.selected_indices],
            }
        plan["buckets"][bkey] = {
            "setup": bucket[0], "color": bucket[1], "digit": bucket[2],
            "quota": q,
            "capacity": int(bucket_caps[bucket]),
            "selected": int(selected_bucket),
            "videos": [v.video_key for v in vids],
        }
        plan["total_selected"] += int(selected_bucket)
    return plan, selections


# ---------------------------------------------------------------------------
# 模块 B：高质量图像保存、模糊度指标与并行抽取（支持断点续跑）
# ---------------------------------------------------------------------------

def _to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    cv2 = _get_cv2()
    if cv2 is not None:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ri = rgb[:, :, 0].astype(np.int32)
    gi = rgb[:, :, 1].astype(np.int32)
    bi = rgb[:, :, 2].astype(np.int32)
    return ((77 * ri + 150 * gi + 29 * bi) >> 8).astype(np.uint8)


def compute_blur_score(rgb: np.ndarray) -> float:
    """清晰度指标：全分辨率灰度图拉普拉斯方差（越大越清晰，越小越模糊）。

    注意：模糊帧不会被过滤丢弃——高速旋转造成的运动模糊是核心困难样本。
    """
    gray = _to_gray_u8(rgb)
    cv2 = _get_cv2()
    if cv2 is not None:
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=1)
        return float(lap.var())
    g = gray.astype(np.float32)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = (
        4.0 * g[1:-1, 1:-1]
        - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    )
    return float(lap[1:-1, 1:-1].var())


def _encode_image_bytes(rgb: np.ndarray, ext: str, jpeg_quality: int) -> bytes:
    cv2 = _get_cv2()
    if ext == "jpg":
        if cv2 is not None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                raise RuntimeError("cv2 JPEG 编码失败")
            return buf.tobytes()
        from PIL import Image  # type: ignore
        bio = io.BytesIO()
        Image.fromarray(rgb).save(bio, format="JPEG", quality=int(jpeg_quality))
        return bio.getvalue()
    if ext == "png":
        if cv2 is not None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            if not ok:
                raise RuntimeError("cv2 PNG 编码失败")
            return buf.tobytes()
        from PIL import Image  # type: ignore
        bio = io.BytesIO()
        Image.fromarray(rgb).save(bio, format="PNG", compress_level=1)
        return bio.getvalue()
    raise PrepareError(f"不支持的图片格式: {ext}")


def save_rgb_image_atomic(rgb: np.ndarray, path: Path, ext: str, jpeg_quality: int) -> None:
    data = _encode_image_bytes(rgb, ext, jpeg_quality)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def is_readable_image(path: Path) -> bool:
    """校验图片存在、非空且结构可读（PIL verify；无 Pillow 时退回 cv2.imread）。"""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
    except OSError:
        return False
    try:
        from PIL import Image  # type: ignore
        with Image.open(path) as im:
            im.verify()
        return True
    except ImportError:
        cv2 = _get_cv2()
        if cv2 is None:
            return False
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return img is not None and img.size > 0
    except Exception:
        return False


def _blur_and_shape_from_image_file(path: Path) -> Tuple[float, int, int]:
    """从已保存图片恢复 blur_score 与 (width, height)（仅在元数据缓存缺失时兜底）。"""
    cv2 = _get_cv2()
    if cv2 is not None:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"无法读取图片: {path}")
        h, w = gray.shape[:2]
        blur = float(cv2.Laplacian(gray, cv2.CV_32F, ksize=1).var())
        return blur, int(w), int(h)
    from PIL import Image  # type: ignore
    with Image.open(path) as im:
        w, h = im.size
        gray = np.asarray(im.convert("L"))
    g = gray.astype(np.float32)
    lap = np.zeros_like(g)
    lap[1:-1, 1:-1] = (
        4.0 * g[1:-1, 1:-1]
        - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    )
    return float(lap[1:-1, 1:-1].var()), int(w), int(h)


def _extract_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """多进程抽取任务：跳过已存在且可读的图片，仅解码缺失帧并写元数据缓存。"""
    t0 = time.time()
    frames_dir = Path(task["frames_dir"])
    meta_dir = Path(task["meta_dir"])
    meta_dir.mkdir(parents=True, exist_ok=True)
    ext = str(task["ext"])
    quality = int(task["jpeg_quality"])
    video_key = str(task["video_key"])
    meta_path = meta_dir / f"{video_key}.json"
    meta_raw = _try_load_json(meta_path)
    meta: Dict[str, Dict[str, Any]] = meta_raw if isinstance(meta_raw, dict) else {}
    meta_dirty = False

    items: List[Dict[str, Any]] = task["items"]
    need_decode: List[Dict[str, Any]] = []
    reused = 0
    recovered = 0
    for item in items:
        idx = int(item["frame_idx"])
        fid = str(item["frame_id"])
        img_path = frames_dir / f"{fid}.{ext}"
        mkey = str(idx)
        m = meta.get(mkey)
        readable = is_readable_image(img_path)
        if readable and isinstance(m, dict) and m.get("blur_score") is not None:
            reused += 1
        elif readable:
            blur, w, h = _blur_and_shape_from_image_file(img_path)
            meta[mkey] = {"blur_score": round(float(blur), 4), "width": int(w), "height": int(h)}
            recovered += 1
            meta_dirty = True
        else:
            need_decode.append(item)

    extracted = 0
    if need_decode:
        want = {int(it["frame_idx"]) for it in need_decode}
        fid_by_idx = {int(it["frame_idx"]): str(it["frame_id"]) for it in need_decode}
        got: Set[int] = set()
        backend = make_backend(task["backend_name"])
        for idx, _t, rgb in backend.iter_frames(
            Path(task["video_path"]), indices=want, resize=None, threads=int(task.get("threads", 1))
        ):
            if idx not in want:
                continue
            if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
                raise RuntimeError(f"{video_key}: 帧 {idx} 解码结果为空或形状非法")
            frame = np.ascontiguousarray(rgb[:, :, :3])
            h, w = int(frame.shape[0]), int(frame.shape[1])
            blur = compute_blur_score(frame)
            fid = fid_by_idx[idx]
            save_rgb_image_atomic(frame, frames_dir / f"{fid}.{ext}", ext, quality)
            meta[str(idx)] = {"blur_score": round(float(blur), 4), "width": w, "height": h}
            got.add(idx)
            extracted += 1
            meta_dirty = True
        missing = want - got
        if missing:
            raise RuntimeError(
                f"{video_key}: 未解码到 {len(missing)} 个选定帧（例: {sorted(missing)[:5]}），"
                "源视频帧数可能与扫描阶段不一致"
            )

    if meta_dirty:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = meta_path.with_name(f".{meta_path.name}.tmp.{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        os.replace(tmp, meta_path)

    records: List[Dict[str, Any]] = []
    for item in items:
        idx = int(item["frame_idx"])
        fid = str(item["frame_id"])
        img_path = frames_dir / f"{fid}.{ext}"
        if not img_path.is_file() or img_path.stat().st_size <= 0:
            raise RuntimeError(f"{video_key}: 输出图片缺失或为空: {img_path}")
        m = meta.get(str(idx))
        if not isinstance(m, dict) or m.get("blur_score") is None:
            raise RuntimeError(f"{video_key}: 缺少帧 {idx} 的元数据缓存")
        records.append({
            "frame_id": fid,
            "image_path": f"frames/{fid}.{ext}",
            "source_video": task["source_video"],
            "frame_idx": idx,
            "timestamp_sec": round(float(item["timestamp_sec"]), 6),
            "setup": task["setup"],
            "color": task["color"],
            "digit": int(task["digit"]),
            "video_id": task["video_id"],
            "video_key": video_key,
            "width": int(m["width"]),
            "height": int(m["height"]),
            "motion_score": round(float(item["motion_score"]), 4),
            "blur_score": round(float(m["blur_score"]), 4),
        })
    return {
        "kind": "extract",
        "video_key": video_key,
        "records": records,
        "extracted": extracted,
        "reused": reused,
        "recovered": recovered,
        "seconds": round(time.time() - t0, 3),
    }


def record_sort_key(rec: Dict[str, Any]) -> Tuple[Any, ...]:
    setup_idx = {s: i for i, s in enumerate(SETUP_ORDER)}
    color_idx = {c: i for i, c in enumerate(COLOR_ORDER)}
    digit_idx = {d: i for i, d in enumerate(DIGIT_ORDER)}
    return (
        setup_idx.get(rec.get("setup"), 99),
        color_idx.get(rec.get("color"), 99),
        digit_idx.get(int(rec.get("digit", 0)), 99),
        natural_key(str(rec.get("video_id", ""))),
        int(rec.get("frame_idx", 0)),
    )


def write_manifest_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise PrepareError(f"manifest 不存在: {path}")
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception as e:
                raise PrepareError(f"manifest 第 {line_no} 行 JSON 解析失败: {e}") from e
            if not isinstance(obj, dict):
                raise PrepareError(f"manifest 第 {line_no} 行不是 JSON 对象")
            records.append(obj)
    return records


def run_scan_phase(
    videos: List[VideoRecord],
    audit_by_key: Dict[str, Dict[str, Any]],
    backend_name: str,
    out_dir: Path,
    workers: int,
    decode_threads: int,
    force_rescan: bool,
) -> Dict[str, Dict[str, Any]]:
    scans: Dict[str, Dict[str, Any]] = {}
    tasks: List[Dict[str, Any]] = []
    for v in videos:
        entry = audit_by_key[v.video_key]
        w_src, h_src = int(entry["width"]), int(entry["height"])
        small_w = SCAN_SMALL_WIDTH
        small_h = max(2, int(round(small_w * h_src / float(w_src) / 2.0)) * 2)
        cfg_hash = scan_config_hash(small_w, small_h)
        cache_path = _scan_cache_path(out_dir, v.video_key)
        st = v.path.stat()
        if not force_rescan:
            loaded = _load_scan_cache(cache_path, cfg_hash, st.st_size, st.st_mtime_ns)
            if loaded is not None:
                scans[v.video_key] = loaded
                continue
        tasks.append({
            "video_key": v.video_key,
            "video_path": str(v.path),
            "backend_name": backend_name,
            "small_w": small_w,
            "small_h": small_h,
            "fps": float(entry["fps"]),
            "expected_frames": int(entry["nb_frames"]),
            "threads": int(decode_threads),
            "cache_path": str(cache_path),
            "scan_config_hash": cfg_hash,
            "source_size": int(st.st_size),
            "source_mtime_ns": int(st.st_mtime_ns),
        })
    print(
        f"[scan] 待扫描 {len(tasks)} 个视频（缓存复用 {len(scans)} 个），"
        f"workers={workers}, 每进程解码线程={decode_threads}",
        flush=True,
    )
    t0 = time.time()
    if tasks:
        run_tasks_parallel(_scan_worker, tasks, workers, label="scan")
        for task in tasks:
            loaded = _load_scan_cache(
                Path(task["cache_path"]), task["scan_config_hash"],
                task["source_size"], task["source_mtime_ns"],
            )
            if loaded is None:
                raise PrepareError(f"扫描缓存写入后校验失败: {task['video_key']}")
            scans[task["video_key"]] = loaded
    print(f"[scan] 完成：共 {len(scans)} 个视频，用时 {time.time() - t0:.1f}s", flush=True)
    return scans


def run_extract_phase(
    videos: List[VideoRecord],
    scans: Dict[str, Dict[str, Any]],
    selections: Dict[str, VideoSelection],
    out_dir: Path,
    backend_name: str,
    workers: int,
    decode_threads: int,
    ext: str,
    jpeg_quality: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    frames_dir = out_dir / "frames"
    meta_dir = out_dir / "cache" / "meta"
    frames_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    tasks: List[Dict[str, Any]] = []
    for v in videos:
        sel = selections.get(v.video_key)
        if sel is None or not sel.selected_indices:
            continue
        scan = scans[v.video_key]
        times = scan["times"]
        motion = scan["motion"]
        items: List[Dict[str, Any]] = []
        for idx in sorted(int(i) for i in sel.selected_indices):
            fid = make_frame_id(v.setup, v.color, v.digit, v.video_id, idx)
            items.append({
                "frame_idx": idx,
                "frame_id": fid,
                "timestamp_sec": float(times[idx]),
                "motion_score": float(motion[idx]),
            })
        tasks.append({
            "video_key": v.video_key,
            "video_path": str(v.path),
            "source_video": v.rel_path,
            "setup": v.setup,
            "color": v.color,
            "digit": v.digit,
            "video_id": v.video_id,
            "items": items,
            "frames_dir": str(frames_dir),
            "meta_dir": str(meta_dir),
            "ext": ext,
            "jpeg_quality": int(jpeg_quality),
            "backend_name": backend_name,
            "threads": int(decode_threads),
        })
    if not tasks:
        raise PrepareError("没有待抽取的帧：所有视频配额均为 0 或选择结果为空")
    total_items = sum(len(t["items"]) for t in tasks)
    print(
        f"[extract] 待抽取 {total_items} 帧 / {len(tasks)} 个视频，"
        f"workers={workers}, 每进程解码线程={decode_threads}，格式={ext}",
        flush=True,
    )
    t0 = time.time()
    results = run_tasks_parallel(_extract_worker, tasks, workers, label="extract")
    all_records: List[Dict[str, Any]] = []
    per_video: List[Dict[str, Any]] = []
    for task, res in zip(tasks, results):
        all_records.extend(res["records"])
        per_video.append({
            "video_key": task["video_key"],
            "records": len(res["records"]),
            "extracted": int(res["extracted"]),
            "reused": int(res["reused"]),
            "recovered_from_image": int(res["recovered"]),
            "seconds": res["seconds"],
        })
    all_records.sort(key=record_sort_key)
    ids = [r["frame_id"] for r in all_records]
    if len(set(ids)) != len(ids):
        raise PrepareError("frame_id 出现重复，命名不满足全局唯一性要求")
    if not all_records:
        raise PrepareError("抽帧结果为空：拒绝生成空数据集")
    manifest_path = out_dir / "manifest.jsonl"
    write_manifest_jsonl(manifest_path, all_records)

    # 每桶质量统计（便于快速核查模糊/运动分布；不做任何过滤）
    bucket_stats: Dict[str, Any] = {}
    for bucket in ALL_BUCKETS:
        rs = [r for r in all_records if (r["setup"], r["color"], int(r["digit"])) == bucket]
        if not rs:
            continue
        motions = np.asarray([r["motion_score"] for r in rs], dtype=np.float64)
        blurs = np.asarray([r["blur_score"] for r in rs], dtype=np.float64)
        bucket_stats[bucket_key_str(bucket)] = {
            "count": len(rs),
            "videos": len({r["video_key"] for r in rs}),
            "motion_p50": round(float(np.percentile(motions, 50)), 4),
            "motion_p90": round(float(np.percentile(motions, 90)), 4),
            "motion_max": round(float(motions.max()), 4),
            "blur_p10": round(float(np.percentile(blurs, 10)), 4),
            "blur_p50": round(float(np.percentile(blurs, 50)), 4),
            "blur_p90": round(float(np.percentile(blurs, 90)), 4),
        }
    elapsed = time.time() - t0
    report = {
        "tool_version": TOOL_VERSION,
        "ext": ext,
        "jpeg_quality": int(jpeg_quality),
        "total_records": len(all_records),
        "total_extracted_new": int(sum(p["extracted"] for p in per_video)),
        "total_reused": int(sum(p["reused"] for p in per_video)),
        "total_recovered_from_image": int(sum(p["recovered_from_image"] for p in per_video)),
        "extract_elapsed_sec": round(elapsed, 2),
        "blur_metric": "full-resolution grayscale Laplacian variance (higher = sharper; blurry frames are NEVER filtered)",
        "manifest_path": str(manifest_path),
        "per_video": per_video,
        "bucket_stats": bucket_stats,
    }
    print(
        f"[extract] 完成：{len(all_records)} 帧（新抽 {report['total_extracted_new']}，"
        f"复用 {report['total_reused']}），用时 {elapsed:.1f}s；manifest -> {manifest_path}",
        flush=True,
    )
    return all_records, report


# ---------------------------------------------------------------------------
# 模块 C：严防数据泄漏的多维划分
# ---------------------------------------------------------------------------

def group_frames_by_bucket(records: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int], List[Dict[str, Any]]]:
    groups: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(str(r["setup"]), str(r["color"]), int(r["digit"]))].append(r)
    for b in groups:
        groups[b].sort(key=record_sort_key)
    return groups


def _split_video_time_blocks(
    recs: List[Dict[str, Any]],
    split_names: Sequence[str],
    fractions: Sequence[float],
    guard_sec: float,
) -> Tuple[Dict[str, List[str]], List[str], Dict[str, Any]]:
    """对单个视频按“已抽帧累计帧数分位点”切分连续时间块，并在切点处扣除居中隔离带。

    关键点：
      - 候选切点取自排序后的已抽帧时间戳 times[j]（累计帧数分位点）；并直接以切点为中心
        抠出总宽 = guard_sec（半宽 guard_sec/2）的隔离带，使相邻不同 split 的任意两帧
        时间差严格 > guard_sec；
      - 在候选切点组合中挑选“有效帧（未被隔离带丢弃）比例”最接近目标 fractions，
        且 val（以及 test）至少保留 min_required 帧（n>=60 时为 15 帧）的组合，
        避免按 wall-clock 百分比在运动稀疏段切出极少帧；
      - 帧数/跨度不足以满足隔离带时退化为全部归入 train（并记录原因）。
    """
    out: Dict[str, List[str]] = {name: [] for name in split_names}
    dropped: List[str] = []
    recs_sorted = sorted(recs, key=lambda r: (float(r["timestamp_sec"]), int(r["frame_idx"])))
    n = len(recs_sorted)
    if n == 0:
        return out, dropped, {"type": "single_video_unsplittable", "reason": "no frames"}
    times = np.asarray([float(r["timestamp_sec"]) for r in recs_sorted], dtype=np.float64)
    span = float(times[-1] - times[0]) if n >= 2 else 0.0
    guard = float(guard_sec)
    h = guard / 2.0
    k = len(split_names)
    fr = [float(x) for x in fractions]
    min_required_default = (
        15 if n >= 60 else max(1, int(math.floor(n * min(fr[1:]) * 0.5)))
    ) if len(fr) > 1 else 1

    def _assign_with_cuts(cut_indices: Sequence[int]) -> Tuple[Dict[str, List[str]], List[str], List[float]]:
        cut_ts = [float(times[j]) for j in cut_indices]
        res: Dict[str, List[str]] = {name: [] for name in split_names}
        drop: List[str] = []
        for r, t in zip(recs_sorted, times.tolist()):
            fid = str(r["frame_id"])
            if k == 2:
                c1 = cut_ts[0]
                if t < c1 - h:
                    res[split_names[0]].append(fid)
                elif t > c1 + h:
                    res[split_names[1]].append(fid)
                else:
                    drop.append(fid)
            else:
                c1, c2 = cut_ts[0], cut_ts[1]
                if t < c1 - h:
                    res[split_names[0]].append(fid)
                elif c1 + h < t < c2 - h:
                    res[split_names[1]].append(fid)
                elif t > c2 + h:
                    res[split_names[2]].append(fid)
                else:
                    drop.append(fid)
        return res, drop, cut_ts

    # 退化：帧数或时间跨度不足（无法同时布下 k 个非空块与隔离带）
    if n < k or span <= 0.0 or (k - 1) * guard >= span:
        out["train"].extend(str(r["frame_id"]) for r in recs_sorted)
        return out, dropped, {
            "type": "single_video_unsplittable", "video_key": str(recs_sorted[0]["video_key"]),
            "span_sec": round(span, 4), "guard_sec": guard,
            "note": "帧数或时间跨度不足以构造含隔离带的多块划分，全部归入 train",
        }

    # 预计算：对候选切点 c = times[j]，left[j] = #(t < c - h)，right[j] = #(t <= c + h)
    left = np.searchsorted(times, times - h, side="left")
    right = np.searchsorted(times, times + h, side="right")
    fr_arr = np.asarray(fr, dtype=np.float64)
    chosen_cuts: Optional[Tuple[int, ...]] = None
    used_min_req = 0
    best_prop_err = math.inf
    for min_req in (min_required_default, 1):
        if k == 2:
            train_cnt = left.astype(np.float64)
            val_cnt = (n - right).astype(np.float64)
            valid = train_cnt + val_cnt
            with np.errstate(divide="ignore", invalid="ignore"):
                prop_err = (
                    (train_cnt - fr_arr[0] * valid) ** 2
                    + (val_cnt - fr_arr[1] * valid) ** 2
                ) / np.maximum(valid, 1.0)
            mask = (train_cnt >= 1) & (val_cnt >= min_req) & (valid > 0)
            score = np.where(mask, prop_err + 1e-9 * (n - valid), np.inf)
            best_j = int(np.argmin(score))
            if math.isfinite(float(score[best_j])):
                chosen_cuts = (best_j,)
                used_min_req = min_req
                best_prop_err = float(prop_err[best_j])
                break
        else:
            # 二维候选组合 (j1, j2), j1 < j2
            j = np.arange(n)
            j1 = j[:, None]
            j2 = j[None, :]
            train_cnt = left[:, None].astype(np.float64) * np.ones((1, n), dtype=np.float64)
            val_cnt = np.maximum(0, left[None, :] - right[:, None]).astype(np.float64)
            test_cnt = (n - right[None, :]).astype(np.float64) * np.ones((n, 1), dtype=np.float64)
            valid = train_cnt + val_cnt + test_cnt
            with np.errstate(divide="ignore", invalid="ignore"):
                prop_err = (
                    (train_cnt - fr_arr[0] * valid) ** 2
                    + (val_cnt - fr_arr[1] * valid) ** 2
                    + (test_cnt - fr_arr[2] * valid) ** 2
                ) / np.maximum(valid, 1.0)
            mask = (
                (j1 < j2) & (train_cnt >= 1) & (val_cnt >= min_req)
                & (test_cnt >= min_req) & (valid > 0)
            )
            score = np.where(mask, prop_err + 1e-9 * (n - valid), np.inf)
            flat_idx = int(np.argmin(score))
            best_score = float(score.ravel()[flat_idx])
            if math.isfinite(best_score):
                bj1, bj2 = divmod(flat_idx, n)
                chosen_cuts = (int(bj1), int(bj2))
                used_min_req = min_req
                best_prop_err = float(prop_err.ravel()[flat_idx])
                break
    if chosen_cuts is None:
        out["train"].extend(str(r["frame_id"]) for r in recs_sorted)
        return out, dropped, {
            "type": "single_video_unsplittable", "video_key": str(recs_sorted[0]["video_key"]),
            "span_sec": round(span, 4), "guard_sec": guard,
            "note": "无法在满足隔离带约束下为非 train split 留出有效帧，全部归入 train",
        }

    res, drop, cut_ts = _assign_with_cuts(chosen_cuts)
    counts_valid = {name: len(res[name]) for name in split_names}
    valid_total = max(1, int(sum(counts_valid.values())))
    info = {
        "type": "single_video_time_blocks",
        "video_key": str(recs_sorted[0]["video_key"]),
        "span_sec": round(span, 4),
        "guard_sec": guard,
        "guard_total_width_sec": guard,
        "guard_half_width_sec": h,
        "method": "cumulative-frame-quantile cuts + guard band centered on each cut (total width = guard_sec)",
        "target_valid_fractions": {name: f for name, f in zip(split_names, fr)},
        "cut_frame_indices": [int(x) for x in chosen_cuts],
        "cut_timestamps_sec": [round(c, 6) for c in cut_ts],
        "guard_bands_sec": [[round(c - h, 6), round(c + h, 6)] for c in cut_ts],
        "valid_counts": counts_valid,
        "valid_fractions": {name: round(counts_valid[name] / float(valid_total), 4) for name in split_names},
        "proportion_fit_error": round(float(best_prop_err), 6),
        "min_required_valid_frames_per_holdout_split": int(used_min_req),
        "guard_dropped_count": len(drop),
    }
    return res, drop, info


def split_bucket_frames(
    frames: List[Dict[str, Any]],
    three_way: bool,
    seed: int,
    guard_sec: float,
    bucket_key: str,
) -> Tuple[Dict[str, List[str]], List[str], Dict[str, Any]]:
    """单个 (setup,color,digit) 桶内的防泄漏划分单元。

    - 桶内 n >= 3 个视频（three_way）：按完整视频切分（确定性随机分配）；
    - 桶内恰有 n == 2 个视频且 three_way：1 个完整视频作为 test，另 1 个视频按
      “连续时间块 + >= guard_sec 隔离带”切分为 train/val（约 80%/20%），保证
      train/val/test 均覆盖该桶；
    - 桶内只有 1 个视频：按已抽帧累计帧数分位点切连续时间块，切点居中扣除 >= guard_sec
      隔离带（three_way 下有效帧比例约 70/15/15）；
    - 两路划分（loco/lodo 的 held-in 数据）：n >= 2 仍按完整视频切分，n == 1 按时间块+隔离带。
    """
    split_names = ["train", "val", "test"] if three_way else ["train", "val"]
    out: Dict[str, List[str]] = {n: [] for n in split_names}
    dropped: List[str] = []
    if not frames:
        return out, dropped, {"type": "empty"}

    by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in frames:
        by_video[str(r["video_key"])].append(r)
    video_keys = sorted(by_video.keys(), key=natural_key)
    n = len(video_keys)

    if n >= 2:
        if three_way and n == 2:
            # n == 2 桶：保留 1 个完整视频作为 test；另 1 个视频做 train/val 时间块切分。
            # 选择帧数更多的视频用于 train/val 切分，确保 val 也能获得足够帧（平局用稳定随机打破）。
            order = video_keys[:]
            stable_rng(seed, "split", "video", bucket_key, "three").shuffle(order)
            tie_rank = {vk: i for i, vk in enumerate(order)}
            block_vk = max(video_keys, key=lambda vk: (len(by_video[vk]), -tie_rank[vk]))
            test_vk = [vk for vk in video_keys if vk != block_vk][0]
            sub, dropped, block_info = _split_video_time_blocks(
                by_video[block_vk], ["train", "val"], [0.80, 0.20], guard_sec
            )
            out["train"].extend(sub["train"])
            out["val"].extend(sub["val"])
            recs_test = sorted(by_video[test_vk], key=lambda r: int(r["frame_idx"]))
            out["test"].extend(str(r["frame_id"]) for r in recs_test)
            info = {
                "type": "whole_video_test_plus_time_blocks_train_val",
                "test_video": test_vk,
                "test_video_frames": len(recs_test),
                "time_block_video": block_vk,
                "time_block_video_frames": len(by_video[block_vk]),
                "time_block_protocol": block_info,
                "guard_dropped_count": len(dropped),
            }
            return out, dropped, info

        if three_way:
            n_test = max(1, int(round(0.2 * n)))
            n_val = max(1, int(round(0.2 * n))) if (n - n_test) >= 2 else 0
            n_train = n - n_test - n_val
            if n_train < 1:
                n_val = 0
                n_test = max(1, n - 1)
                n_train = n - n_test
            counts = {"train": n_train, "val": n_val, "test": n_test}
        else:
            n_val = max(1, int(round(0.2 * n)))
            if n_val >= n:
                n_val = n - 1
            counts = {"train": n - n_val, "val": n_val}
        order = video_keys[:]
        stable_rng(seed, "split", "video", bucket_key, "three" if three_way else "two").shuffle(order)
        assignments: Dict[str, str] = {}
        pos = 0
        for name in split_names:
            for vk in order[pos:pos + counts[name]]:
                assignments[vk] = name
            pos += counts[name]
        for vk in video_keys:
            sname = assignments[vk]
            recs = sorted(by_video[vk], key=lambda r: int(r["frame_idx"]))
            out[sname].extend(str(r["frame_id"]) for r in recs)
        info = {"type": "whole_video", "counts": counts, "video_assignments": assignments}
        return out, dropped, info

    # n == 1：按已抽帧累计帧数分位点 + 居中隔离带的时间块切分
    vk = video_keys[0]
    fracs = [0.70, 0.15, 0.15] if three_way else [0.80, 0.20]
    sub, dropped, info = _split_video_time_blocks(by_video[vk], split_names, fracs, guard_sec)
    for name in split_names:
        out[name].extend(sub[name])
    return out, dropped, info


def summarize_splits(splits: Dict[str, List[str]], by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for name, ids in splits.items():
        recs = [by_id[i] for i in ids if i in by_id]
        bucket_counts: Counter = Counter()
        setup_counts: Counter = Counter()
        color_counts: Counter = Counter()
        digit_counts: Counter = Counter()
        for r in recs:
            bucket_counts[bucket_key_str((str(r["setup"]), str(r["color"]), int(r["digit"])))] += 1
            setup_counts[str(r["setup"])] += 1
            color_counts[str(r["color"])] += 1
            digit_counts[str(int(r["digit"]))] += 1
        summary[name] = {
            "frames": len(ids),
            "videos": len({str(r["video_key"]) for r in recs}),
            "video_keys": sorted({str(r["video_key"]) for r in recs}, key=natural_key),
            "buckets_covered": len(bucket_counts),
            "buckets": {k: int(bucket_counts[k]) for k in sorted(bucket_counts.keys())},
            "setups": {k: int(setup_counts[k]) for k in sorted(setup_counts.keys())},
            "colors": {k: int(color_counts[k]) for k in sorted(color_counts.keys())},
            "digits": {k: int(digit_counts[k]) for k in sorted(digit_counts.keys())},
        }
    return summary


def finalize_split_object(obj: Dict[str, Any], by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    for name in obj["splits"]:
        obj["splits"][name].sort(key=lambda fid: record_sort_key(by_id[fid]) if fid in by_id else (99,))
    obj["summary"] = summarize_splits(obj["splits"], by_id)
    return obj


def build_video_holdout(records: List[Dict[str, Any]], seed: int, guard_sec: float) -> Dict[str, Any]:
    by_bucket = group_frames_by_bucket(records)
    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    bucket_info: Dict[str, Any] = {}
    dropped_ids: List[str] = []
    for bucket in ALL_BUCKETS:
        frames = by_bucket.get(bucket, [])
        if not frames:
            continue
        bkey = bucket_key_str(bucket)
        sub, dropped, info = split_bucket_frames(frames, True, seed, guard_sec, bkey)
        for n in splits:
            splits[n].extend(sub[n])
        dropped_ids.extend(dropped)
        bucket_info[bkey] = info
    return {
        "name": "video_holdout",
        "description": (
            "主训练/验证/测试划分：n>=3 视频桶按完整视频切分；n==2 视频桶保留 1 个完整视频作为 test，"
            "另 1 个视频按连续时间块（约 80/20）+ >=guard_buffer_sec 隔离带切分 train/val；"
            "仅含 1 个视频的桶按已抽帧累计帧数分位点切连续时间块（约 70/15/15 有效帧）并在切点居中扣除 "
            ">=guard_buffer_sec 隔离带，杜绝同一视频相邻帧跨集合泄漏。"
        ),
        "seed": int(seed),
        "guard_buffer_sec": float(guard_sec),
        "guard_dropped_frame_ids": sorted(dropped_ids),
        "protocol": {
            "unit": (
                "n>=3 whole-video; n==2 whole-video test + contiguous time blocks (80/20) for train/val with guard; "
                "n==1 cumulative-frame-quantile time blocks (70/15/15 valid frames) with centered guard band"
            ),
            "fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
            "two_video_block_fractions": {"train": 0.80, "val": 0.20},
            "bucket_protocols": bucket_info,
            "guard_dropped_frames_total": len(dropped_ids),
        },
        "splits": splits,
    }


def build_loco_holdout(records: List[Dict[str, Any]], seed: int, guard_sec: float) -> Dict[str, Any]:
    held_out_setup = "f15_d5m_flat"
    test_frames = [r for r in records if str(r["setup"]) == held_out_setup]
    held_in = [r for r in records if str(r["setup"]) != held_out_setup]
    by_bucket = group_frames_by_bucket(held_in)
    splits: Dict[str, List[str]] = {
        "train": [],
        "val": [],
        "test": [str(r["frame_id"]) for r in sorted(test_frames, key=record_sort_key)],
    }
    bucket_info: Dict[str, Any] = {}
    dropped_total = 0
    for bucket in ALL_BUCKETS:
        frames = by_bucket.get(bucket, [])
        if not frames:
            continue
        bkey = bucket_key_str(bucket)
        sub, dropped, info = split_bucket_frames(frames, False, seed, guard_sec, bkey)
        splits["train"].extend(sub["train"])
        splits["val"].extend(sub["val"])
        dropped_total += len(dropped)
        bucket_info[bkey] = info
    return {
        "name": "loco_holdout_5m",
        "description": (
            "Leave-One-Camera-Setup-Out：test 严格为全部 f15_d5m_flat（15mm/5m 平视）帧，"
            "train/val 仅来自 f24_d2m_top 与 f24_d3m_flat（内部按视频/时间块+隔离带防泄漏切分），"
            "用于验证跨焦距与远距泛化。"
        ),
        "seed": int(seed),
        "guard_buffer_sec": float(guard_sec),
        "protocol": {
            "held_out_setup": held_out_setup,
            "held_in_setups": ["f24_d2m_top", "f24_d3m_flat"],
            "held_in_fractions": {"train": 0.80, "val": 0.20},
            "bucket_protocols": bucket_info,
            "guard_dropped_frames_total": int(dropped_total),
        },
        "splits": splits,
    }


def build_lodo_holdout(records: List[Dict[str, Any]], seed: int, guard_sec: float) -> Dict[str, Any]:
    held_out_digit = 4
    test_frames = [r for r in records if int(r["digit"]) == held_out_digit]
    held_in = [r for r in records if int(r["digit"]) != held_out_digit]
    by_bucket = group_frames_by_bucket(held_in)
    splits: Dict[str, List[str]] = {
        "train": [],
        "val": [],
        "test": [str(r["frame_id"]) for r in sorted(test_frames, key=record_sort_key)],
    }
    bucket_info: Dict[str, Any] = {}
    dropped_total = 0
    for bucket in ALL_BUCKETS:
        if bucket[2] == held_out_digit:
            continue
        frames = by_bucket.get(bucket, [])
        if not frames:
            continue
        bkey = bucket_key_str(bucket)
        sub, dropped, info = split_bucket_frames(frames, False, seed, guard_sec, bkey)
        splits["train"].extend(sub["train"])
        splits["val"].extend(sub["val"])
        dropped_total += len(dropped)
        bucket_info[bkey] = info
    return {
        "name": "lodo_holdout_digit4",
        "description": (
            "Leave-One-Digit-Out：test 严格为全部数字 4 帧，train/val 仅包含数字 {1,3,7}"
            "（内部按视频/时间块+隔离带防泄漏切分），用于后续验证 Digit-Swap 合成管线真实性。"
        ),
        "seed": int(seed),
        "guard_buffer_sec": float(guard_sec),
        "protocol": {
            "held_out_digit": held_out_digit,
            "held_in_digits": [1, 3, 7],
            "held_in_fractions": {"train": 0.80, "val": 0.20},
            "bucket_protocols": bucket_info,
            "guard_dropped_frames_total": int(dropped_total),
        },
        "splits": splits,
    }


def _tertile_bins(values: np.ndarray) -> np.ndarray:
    """把数值按三分位划为 0/1/2（低/中/高）；常量数组全部归入中位 1。"""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    vmin, vmax = float(v.min()), float(v.max())
    if vmax - vmin <= 1e-12:
        return np.ones(n, dtype=np.int64)
    e1, e2 = np.percentile(v, [100.0 / 3.0, 200.0 / 3.0])
    bins = np.searchsorted(np.asarray([e1, e2], dtype=np.float64), v, side="right")
    return np.clip(bins, 0, 2).astype(np.int64)


def _allocate_stratum_counts(caps: Dict[str, int], total: int, seed: int, tag: str) -> Dict[str, int]:
    keys = list(caps.keys())
    out = {k: 0 for k in keys}
    avail_sum = sum(caps.values())
    if total <= 0 or avail_sum <= 0:
        return out
    if total >= avail_sum:
        return dict(caps)
    raw = {k: total * caps[k] / float(avail_sum) for k in keys}
    base = {k: int(math.floor(raw[k])) for k in keys}
    left = int(total - sum(base.values()))
    tie_order = keys[:]
    stable_rng(seed, tag, "tie").shuffle(tie_order)
    tie_rank = {k: i for i, k in enumerate(tie_order)}
    perm = sorted(keys, key=lambda k: (-(raw[k] - base[k]), tie_rank[k]))
    for k in perm:
        if left <= 0:
            break
        if base[k] < caps[k]:
            base[k] += 1
            left -= 1
    out.update(base)
    return out


def sample_gold_for_bucket(
    frames: List[Dict[str, Any]],
    k: int,
    seed: int,
    bucket_key: str,
    split_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    """在单个桶内（仅使用 video_holdout 有效帧）按 motion_score × blur_score 九宫格分层抽样。

    保证至少 40% 困难切片，并为每个 item 标注其所属 `video_holdout_split`。
    """
    n = len(frames)
    k = min(int(k), n)
    if k <= 0:
        return []
    recs = sorted(frames, key=record_sort_key)
    motion = np.asarray([float(r["motion_score"]) for r in recs], dtype=np.float64)
    blur = np.asarray([float(r["blur_score"]) for r in recs], dtype=np.float64)
    m_bin = _tertile_bins(motion)           # 0=低运动, 2=高运动
    b_bin = _tertile_bins(blur)             # 0=低清晰度(模糊), 2=高清晰度
    is_hard = (m_bin == 2) | (b_bin == 0)
    hard_idx = [i for i in range(n) if bool(is_hard[i])]
    easy_idx = [i for i in range(n) if not bool(is_hard[i])]

    target_hard_min = int(math.ceil(0.4 * k))
    desired_hard = int(math.ceil(0.5 * k))
    n_hard = min(len(hard_idx), max(target_hard_min, desired_hard))
    n_easy = k - n_hard
    if n_easy > len(easy_idx):
        n_easy = len(easy_idx)
        n_hard = min(len(hard_idx), k - n_easy)
    # 若非困难不足，尽量从剩余困难补足（不会超过可用量）
    if n_hard + n_easy < k:
        n_hard = min(len(hard_idx), k - n_easy)
    n_easy = k - n_hard

    def _stratum_key(i: int) -> str:
        return f"m{int(m_bin[i])}_b{int(b_bin[i])}"

    def _pick(pool: List[int], count: int) -> List[int]:
        if count <= 0 or not pool:
            return []
        strata: Dict[str, List[int]] = defaultdict(list)
        for i in pool:
            strata[_stratum_key(i)].append(i)
        caps = {key: len(vals) for key, vals in strata.items()}
        alloc = _allocate_stratum_counts(caps, count, seed, f"gold|{bucket_key}|strata")
        chosen: List[int] = []
        for key in sorted(strata.keys()):
            cnt = int(alloc.get(key, 0))
            if cnt <= 0:
                continue
            candidates = sorted(strata[key])
            rng = stable_rng(seed, "gold", bucket_key, "stratum", key)
            picked = rng.sample(candidates, cnt)
            chosen.extend(picked)
        return chosen

    chosen_hard = _pick(hard_idx, n_hard)
    chosen_easy = _pick(easy_idx, n_easy)
    chosen = sorted(set(chosen_hard) | set(chosen_easy))
    if len(chosen) < k:
        # 极少数退化情形（例如分层计数误差）：用确定性剩余帧补齐
        rest = [i for i in range(n) if i not in set(chosen)]
        rng = stable_rng(seed, "gold", bucket_key, "fill")
        need = k - len(chosen)
        chosen.extend(rng.sample(rest, min(need, len(rest))))
        chosen = sorted(set(chosen))

    items: List[Dict[str, Any]] = []
    for i in chosen:
        r = recs[i]
        items.append({
            "frame_id": str(r["frame_id"]),
            "image_path": str(r["image_path"]),
            "source_video": str(r["source_video"]),
            "setup": str(r["setup"]),
            "color": str(r["color"]),
            "digit": int(r["digit"]),
            "video_id": str(r["video_id"]),
            "video_key": str(r["video_key"]),
            "frame_idx": int(r["frame_idx"]),
            "timestamp_sec": float(r["timestamp_sec"]),
            "motion_score": float(r["motion_score"]),
            "blur_score": float(r["blur_score"]),
            "motion_bin": int(m_bin[i]),
            "blur_bin": int(b_bin[i]),
            "stratum": _stratum_key(i),
            "is_hard": bool(is_hard[i]),
            "video_holdout_split": str(split_map[str(r["frame_id"])]),
        })
    return items


def build_gold_candidates(
    records: List[Dict[str, Any]],
    gold_count: int,
    seed: int,
    split_map: Dict[str, str],
) -> Dict[str, Any]:
    """人工精标 Gold 种子候选集：严格只从 video_holdout 有效帧（train∪val∪test）分层抽样。

    `split_map` 为 frame_id -> "train"|"val"|"test" 的映射（来自 video_holdout），
    隔离带丢弃帧不在其中，因此不会进入 gold。
    """
    eligible_records = [r for r in records if str(r["frame_id"]) in split_map]
    by_bucket = group_frames_by_bucket(eligible_records)
    caps = {bucket: len(by_bucket.get(bucket, [])) for bucket in ALL_BUCKETS}
    quotas = water_fill_quotas(caps, gold_count, seed, tag="gold_bucket_quota")
    items: List[Dict[str, Any]] = []
    per_bucket: Dict[str, Any] = {}
    for bucket in ALL_BUCKETS:
        frames = by_bucket.get(bucket, [])
        bkey = bucket_key_str(bucket)
        k = int(quotas.get(bucket, 0))
        if not frames:
            continue
        picked = sample_gold_for_bucket(frames, k, seed, bkey, split_map)
        picked.sort(key=lambda it: (natural_key(it["video_id"]), int(it["frame_idx"])))
        items.extend(picked)
        hard_n = sum(1 for it in picked if it["is_hard"])
        per_bucket[bkey] = {
            "count": len(picked),
            "hard_count": int(hard_n),
            "hard_fraction": round(hard_n / len(picked), 4) if picked else 0.0,
            "available_frames": len(frames),
        }
    hard_total = sum(1 for it in items if it["is_hard"])
    split_counts = Counter(it["video_holdout_split"] for it in items)
    splits = {"gold": [it["frame_id"] for it in items]}
    summary = {
        "gold": {
            "frames": len(items),
            "videos": len({it["video_key"] for it in items}),
            "buckets_covered": len(per_bucket),
            "hard_count": int(hard_total),
            "hard_fraction": round(hard_total / len(items), 4) if items else 0.0,
            "by_video_holdout_split": {
                k: int(split_counts.get(k, 0)) for k in ("train", "val", "test")
            },
            "eligible_frames_total": len(eligible_records),
            "per_bucket": per_bucket,
        }
    }
    return {
        "name": "gold_seed_candidates",
        "description": (
            "人工精标 Gold 种子候选集：仅从 video_holdout 的有效帧（train ∪ val ∪ test，"
            "严格排除 guard_dropped 隔离带废帧）中抽取；覆盖全部 24 个 (setup,color,digit) 桶，"
            "桶内按 motion_score 三分位 × blur_score 三分位 9 层分层抽样，并刻意保证 >=40% 来自"
            "高运动/低清晰度困难切片（motion_bin==2 或 blur_bin==0）；每个 item 带 "
            "video_holdout_split 字段以区分 gold_train/val 与独立 gold_test。"
        ),
        "seed": int(seed),
        "requested_count": int(gold_count),
        "count": len(items),
        "hard_definition": "motion_bin == 2 (top tertile motion) OR blur_bin == 0 (bottom tertile blur_score / blurriest)",
        "source_pool": "video_holdout valid frames (train U val U test), guard_dropped frames excluded",
        "splits": splits,
        "items": items,
        "summary": summary,
    }


def write_split_bundle(split_dir: Path, obj: Dict[str, Any]) -> None:
    name = obj["name"]
    write_json_atomic(split_dir / f"{name}.json", obj)
    splits = obj["splits"]
    if len(splits) == 1:
        only = next(iter(splits.values()))
        _atomic_write_text(split_dir / f"{name}.txt", "\n".join(only) + ("\n" if only else ""))
    else:
        for sname, ids in splits.items():
            _atomic_write_text(
                split_dir / f"{name}_{sname}.txt",
                "\n".join(ids) + ("\n" if ids else ""),
            )


# ---------------------------------------------------------------------------
# 模块 D：目视自检拼图
# ---------------------------------------------------------------------------

def _load_preview_font(size: int) -> Any:
    from PIL import ImageFont  # type: ignore
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ):
        if os.path.isfile(cand):
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def build_preview_grid(records: List[Dict[str, Any]], out_dir: Path, seed: int) -> Dict[str, Any]:
    """生成 4x4 抽样拼图 preview_grid.jpg（标注 setup/color/digit/motion/blur）。"""
    if not records:
        raise PrepareError("manifest 为空，无法生成 preview_grid.jpg")
    from PIL import Image, ImageDraw  # type: ignore

    by_bucket: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = group_frames_by_bucket(records)
    present = [b for b in ALL_BUCKETS if b in by_bucket]
    if not present:
        present = sorted(by_bucket.keys(), key=lambda b: bucket_key_str(b))
    rng = stable_rng(seed, "preview", "buckets")
    buckets_shuffled = present[:]
    rng.shuffle(buckets_shuffled)

    chosen: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    # 第一轮：尽量覆盖 16 个不同桶；不足时循环补选不同帧
    empty_rounds = 0
    while len(chosen) < 16 and empty_rounds <= len(buckets_shuffled) * 2 + 1:
        progressed = False
        for b in buckets_shuffled:
            if len(chosen) >= 16:
                break
            cands = [r for r in by_bucket[b] if str(r["frame_id"]) not in used_ids]
            if not cands:
                continue
            pick = rng.choice(cands)
            chosen.append(pick)
            used_ids.add(str(pick["frame_id"]))
            progressed = True
        if not progressed:
            empty_rounds += 1
            if not any(str(r["frame_id"]) not in used_ids for rs in by_bucket.values() for r in rs):
                break

    tile_w, tile_h = 480, 270
    bar_h = 46
    cell_h = tile_h + bar_h
    cols, rows = 4, 4
    grid = Image.new("RGB", (cols * tile_w, rows * cell_h), (24, 24, 24))
    draw = ImageDraw.Draw(grid)
    font_big = _load_preview_font(15)
    font_small = _load_preview_font(13)
    muted_font = _load_preview_font(18)

    def _draw_text(pos: Tuple[int, int], text: str, fill: Tuple[int, int, int], font: Any) -> None:
        if font is not None:
            draw.text(pos, text, fill=fill, font=font)
        else:
            draw.text(pos, text, fill=fill)

    for i in range(16):
        x = (i % cols) * tile_w
        y = (i // cols) * cell_h
        if i < len(chosen):
            rec = chosen[i]
            img_path = out_dir / str(rec["image_path"])
            try:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    iw, ih = im.size
                    if iw <= 0 or ih <= 0:
                        raise RuntimeError("empty image")
                    src_ratio = iw / float(ih)
                    tile_ratio = tile_w / float(tile_h)
                    if src_ratio > tile_ratio:
                        nw, nh = tile_w, max(1, int(round(tile_w / src_ratio)))
                    else:
                        nh, nw = tile_h, max(1, int(round(tile_h * src_ratio)))
                    resized = im.resize((nw, nh), Image.LANCZOS)
                    ox = x + (tile_w - nw) // 2
                    oy = y + (tile_h - nh) // 2
                    grid.paste(resized, (ox, oy))
            except Exception as e:
                draw.rectangle([x, y, x + tile_w - 1, y + tile_h - 1], fill=(60, 20, 20))
                _draw_text((x + 12, y + 12), f"LOAD ERROR: {type(e).__name__}", (255, 180, 180), muted_font)
            draw.rectangle([x, y + tile_h, x + tile_w - 1, y + cell_h - 1], fill=(0, 0, 0))
            line1 = (
                f"{rec['setup']} | {rec['color']} | d{int(rec['digit'])} | "
                f"v{rec['video_id']} f{int(rec['frame_idx'])}"
            )
            line2 = (
                f"motion={float(rec['motion_score']):.2f}  "
                f"blur={float(rec['blur_score']):.1f}  t={float(rec['timestamp_sec']):.2f}s"
            )
            _draw_text((x + 8, y + tile_h + 4), line1, (255, 255, 255), font_big)
            _draw_text((x + 8, y + tile_h + 25), line2, (255, 214, 102), font_small)
        else:
            draw.rectangle([x, y, x + tile_w - 1, y + cell_h - 1], fill=(48, 48, 48))
            _draw_text((x + 14, y + 14), "no frame", (160, 160, 160), muted_font)
        # 细边框
        draw.rectangle([x, y, x + tile_w - 1, y + cell_h - 1], outline=(90, 90, 90))

    preview_path = out_dir / "preview_grid.jpg"
    tmp = preview_path.with_name(f".{preview_path.name}.tmp.{os.getpid()}")
    grid.save(tmp, format="JPEG", quality=92)
    os.replace(tmp, preview_path)
    return {
        "preview_path": "preview_grid.jpg",
        "grid": "4x4",
        "tile_size": [tile_w, cell_h],
        "items": [str(r["frame_id"]) for r in chosen],
    }


# ---------------------------------------------------------------------------
# 模块 D：自动化完整性校验
# ---------------------------------------------------------------------------

def min_cross_split_gap(times_a: Sequence[float], times_b: Sequence[float]) -> float:
    a = sorted(float(t) for t in times_a)
    b = sorted(float(t) for t in times_b)
    i = j = 0
    best = math.inf
    while i < len(a) and j < len(b):
        d = abs(a[i] - b[j])
        if d < best:
            best = d
        if a[i] < b[j]:
            i += 1
        else:
            j += 1
    return best


def validate_pipeline(
    out_dir: Path,
    guard_sec: float,
    gold_requested: int,
) -> Tuple[Dict[str, Any], List[str]]:
    checks: List[Dict[str, Any]] = []
    failures: List[str] = []

    def add_check(name: str, passed: bool, summary: str, details: Any = None) -> bool:
        entry: Dict[str, Any] = {"name": name, "passed": bool(passed), "summary": summary}
        if details is not None:
            entry["details"] = details
        checks.append(entry)
        if not passed:
            failures.append(f"{name}: {summary}")
        return bool(passed)

    # ---- 1. manifest 解析 / 字段 / 图片存在非空可读 ----
    manifest_path = out_dir / "manifest.jsonl"
    records: List[Dict[str, Any]] = []
    try:
        records = load_manifest(manifest_path)
        manifest_ok = True
        manifest_err = ""
    except Exception as e:
        manifest_ok = False
        manifest_err = f"{type(e).__name__}: {e}"
    add_check(
        "manifest_readable_nonempty",
        manifest_ok and len(records) > 0,
        f"manifest 记录数={len(records)}" if manifest_ok else f"manifest 读取失败: {manifest_err}",
    )
    by_id: Dict[str, Dict[str, Any]] = {}
    schema_errors: List[str] = []
    if manifest_ok:
        for i, r in enumerate(records):
            missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in r]
            if missing:
                schema_errors.append(f"第 {i+1} 条缺少字段 {missing}")
                continue
            fid = str(r["frame_id"])
            if fid in by_id:
                schema_errors.append(f"frame_id 重复: {fid}")
            by_id[fid] = r
            for fld in ("motion_score", "blur_score", "timestamp_sec"):
                try:
                    if not math.isfinite(float(r[fld])):
                        schema_errors.append(f"{fid}: {fld} 非有限值")
                except Exception:
                    schema_errors.append(f"{fid}: {fld} 非数值")
            if int(r.get("width", 0)) <= 0 or int(r.get("height", 0)) <= 0:
                schema_errors.append(f"{fid}: width/height 非法")
            if str(r.get("setup")) not in SETUP_ORDER or str(r.get("color")) not in COLOR_ORDER or int(r.get("digit", -1)) not in DIGIT_ORDER:
                schema_errors.append(f"{fid}: 弱标签非法")
    add_check(
        "manifest_schema_and_unique_ids",
        manifest_ok and len(schema_errors) == 0 and len(records) > 0,
        f"{len(records)} 条记录字段/类型/唯一性校验" + ("" if not schema_errors else f"，发现 {len(schema_errors)} 个问题"),
        {"errors_sample": schema_errors[:10]} if schema_errors else None,
    )

    img_errors: List[str] = []
    n_checked = 0
    total_bytes = 0
    min_size = None
    max_size = None
    for r in records:
        fid = str(r.get("frame_id", "?"))
        ip = r.get("image_path")
        if not isinstance(ip, str) or not ip:
            img_errors.append(f"{fid}: image_path 缺失")
            continue
        p = out_dir / ip
        try:
            if not p.is_file():
                img_errors.append(f"{fid}: 图片不存在 {ip}")
                continue
            sz = p.stat().st_size
        except OSError as e:
            img_errors.append(f"{fid}: 无法 stat {ip}: {e}")
            continue
        if sz <= 0:
            img_errors.append(f"{fid}: 图片为空文件 {ip}")
            continue
        if not is_readable_image(p):
            img_errors.append(f"{fid}: 图片不可读 {ip}")
            continue
        n_checked += 1
        total_bytes += sz
        min_size = sz if min_size is None else min(min_size, sz)
        max_size = sz if max_size is None else max(max_size, sz)
    add_check(
        "output_images_exist_nonempty_readable",
        len(img_errors) == 0 and n_checked == len(records) and len(records) > 0,
        f"校验 {n_checked}/{len(records)} 张图片存在、非空且可读"
        + ("" if not img_errors else f"，失败 {len(img_errors)} 张"),
        {
            "checked": n_checked,
            "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 3),
            "min_size_bytes": min_size,
            "max_size_bytes": max_size,
            "errors_sample": img_errors[:10],
        } if img_errors or n_checked > 0 else None,
    )

    split_dir = out_dir / "splits"

    def _load_split_obj(name: str) -> Optional[Dict[str, Any]]:
        obj = _try_load_json(split_dir / f"{name}.json")
        if not isinstance(obj, dict) or not isinstance(obj.get("splits"), dict):
            return None
        return obj

    # ---- 2. 三套监督划分的互斥 / 非空 / ID 合法性 ----
    expected_split_names = ("video_holdout", "loco_holdout_5m", "lodo_holdout_digit4")
    loaded: Dict[str, Optional[Dict[str, Any]]] = {}
    for name in expected_split_names:
        obj = _load_split_obj(name)
        loaded[name] = obj
        if obj is None:
            add_check(f"{name}_disjoint_nonempty", False, f"划分文件缺失或格式错误: splits/{name}.json")
            continue
        splits = obj["splits"]
        problems: List[str] = []
        split_sets: Dict[str, Set[str]] = {}
        for sname in ("train", "val", "test"):
            ids = splits.get(sname)
            if not isinstance(ids, list):
                problems.append(f"缺少 {sname} 列表")
                split_sets[sname] = set()
                continue
            if len(ids) == 0:
                problems.append(f"{sname} 为空")
            if len(set(ids)) != len(ids):
                problems.append(f"{sname} 内存在重复 ID")
            unknown = [i for i in ids if i not in by_id]
            if unknown:
                problems.append(f"{sname} 含 {len(unknown)} 个 manifest 外的 ID")
            split_sets[sname] = set(ids)
        pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        inter_vals: Dict[str, int] = {}
        for a, b in pairs:
            n_inter = len(split_sets.get(a, set()) & split_sets.get(b, set()))
            inter_vals[f"{a}&{b}"] = n_inter
            if n_inter > 0:
                problems.append(f"{a} ∩ {b} = {n_inter} (非空!)")
        ok = len(problems) == 0
        add_check(
            f"{name}_disjoint_nonempty",
            ok,
            f"train={len(split_sets.get('train', set()))} val={len(split_sets.get('val', set()))} "
            f"test={len(split_sets.get('test', set()))}；交集={inter_vals}"
            + ("" if ok else f"；问题: {'；'.join(problems)}"),
            {"intersections": inter_vals},
        )

    # ---- 3. 三套划分均校验：同视频跨 split 最小时间间隔 >= guard_sec ----
    def _run_guard_check(split_name: str, obj: Optional[Dict[str, Any]]) -> None:
        check_name = f"{split_name}_guard_buffer_ge_3s"
        if obj is None:
            add_check(check_name, False, f"{split_name} 未成功加载")
            return
        per_video: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for sname, ids in obj["splits"].items():
            if not isinstance(ids, list):
                continue
            for fid in ids:
                rec = by_id.get(fid)
                if rec is None:
                    continue
                per_video[str(rec["video_key"])][sname].append(float(rec["timestamp_sec"]))
        spanning: List[Dict[str, Any]] = []
        violations: List[str] = []
        min_overall = math.inf
        for vk in sorted(per_video.keys(), key=natural_key):
            d = per_video[vk]
            names = [n for n in ("train", "val", "test") if n in d]
            if len(names) < 2:
                continue
            vid_min = math.inf
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    gap = min_cross_split_gap(d[names[i]], d[names[j]])
                    if gap < vid_min:
                        vid_min = gap
            min_overall = min(min_overall, vid_min)
            spanning.append({
                "video_key": vk,
                "splits": names,
                "min_cross_split_gap_sec": round(float(vid_min), 4),
            })
            if not (vid_min + 1e-9 >= float(guard_sec)):
                violations.append(f"{vk}: min_gap={vid_min:.4f}s < guard={guard_sec:.4f}s")
        # 若对象显式记录了 guard_dropped_frame_ids，校验其与 manifest-(train∪val∪test) 一致
        dropped_note = ""
        if isinstance(obj.get("guard_dropped_frame_ids"), list):
            union_ids: Set[str] = set()
            for sname in ("train", "val", "test"):
                union_ids.update(obj["splits"].get(sname, []) or [])
            derived_dropped = set(by_id.keys()) - union_ids
            stored_dropped = {str(x) for x in obj["guard_dropped_frame_ids"]}
            if stored_dropped != derived_dropped:
                violations.append(
                    "guard_dropped_frame_ids 与 manifest-(train∪val∪test) 不一致: "
                    f"stored={len(stored_dropped)}, derived={len(derived_dropped)}"
                )
            dropped_note = f"，guard_dropped={len(stored_dropped)}"
        # 若无任何视频跨 split（全部按完整视频切分），隔离带条件平凡满足；
        # 只要存在同视频跨 split，则所有跨 split 帧对的最小时间间隔必须 >= guard_sec。
        guard_ok = len(violations) == 0
        add_check(
            check_name,
            guard_ok,
            (
                f"同视频跨 split 的视频数={len(spanning)}，最小时间间隔={round(float(min_overall), 4)}s，"
                f"要求 >= {guard_sec:.2f}s；违规={len(violations)}{dropped_note}"
            ) if len(spanning) > 0 else (
                f"无同视频跨 split（全部按完整视频切分），时间隔离带条件平凡满足；要求 >= {guard_sec:.2f}s{dropped_note}"
            ),
            {"spanning_videos": spanning, "violations": violations[:10]},
        )

    _run_guard_check("video_holdout", loaded.get("video_holdout"))
    _run_guard_check("loco_holdout_5m", loaded.get("loco_holdout_5m"))
    _run_guard_check("lodo_holdout_digit4", loaded.get("lodo_holdout_digit4"))

    # ---- 3b. video_holdout 的 train/val/test 均覆盖全部 24 桶 ----
    vh = loaded.get("video_holdout")
    if vh is not None:
        present_buckets_vh = {
            bucket_key_str((str(r["setup"]), str(r["color"]), int(r["digit"])))
            for r in records
        }
        total_present_vh = len(present_buckets_vh)
        coverage_vh: Dict[str, int] = {}
        missing_vh: Dict[str, List[str]] = {}
        for sname in ("train", "val", "test"):
            ids = vh["splits"].get(sname, []) or []
            cov = {
                bucket_key_str((str(by_id[fid]["setup"]), str(by_id[fid]["color"]), int(by_id[fid]["digit"])))
                for fid in ids if fid in by_id
            } & present_buckets_vh
            coverage_vh[sname] = len(cov)
            missing_vh[sname] = sorted(present_buckets_vh - cov)
        vh_cover_ok = total_present_vh > 0 and all(
            coverage_vh[s] == total_present_vh for s in ("train", "val", "test")
        )
        add_check(
            "video_holdout_all_splits_cover_24_buckets",
            vh_cover_ok,
            f"train={coverage_vh['train']}/{total_present_vh} val={coverage_vh['val']}/{total_present_vh} "
            f"test={coverage_vh['test']}/{total_present_vh}"
            + ("" if vh_cover_ok else f"；缺失桶={ {k: v for k, v in missing_vh.items() if v} }"),
            {
                "buckets_total": total_present_vh,
                "coverage": coverage_vh,
                "missing": {k: v for k, v in missing_vh.items() if v},
            },
        )
    else:
        add_check("video_holdout_all_splits_cover_24_buckets", False, "video_holdout 未成功加载")

    # ---- 4. loco_holdout_5m：train/val 零 5m；test 严格全部 5m ----
    loco = loaded.get("loco_holdout_5m")
    if loco is not None:
        splits = loco["splits"]
        train_ids = set(splits.get("train", []) or [])
        val_ids = set(splits.get("val", []) or [])
        test_ids = set(splits.get("test", []) or [])
        m5_ids = {str(r["frame_id"]) for r in records if str(r["setup"]) == "f15_d5m_flat"}
        train_m5 = len(train_ids & m5_ids)
        val_m5 = len(val_ids & m5_ids)
        test_extra = len(test_ids - m5_ids)
        test_missing = len(m5_ids - test_ids)
        ok = (train_m5 == 0 and val_m5 == 0 and test_extra == 0 and test_missing == 0 and len(m5_ids) > 0)
        add_check(
            "loco_holdout_5m_zero_train_val_5m_and_test_is_all_5m",
            ok,
            f"5m 总帧数={len(m5_ids)}；train 中 5m={train_m5}，val 中 5m={val_m5}，"
            f"test 非 5m={test_extra}，test 缺失 5m={test_missing}",
            {
                "m5_total": len(m5_ids), "train_has_5m": train_m5, "val_has_5m": val_m5,
                "test_non_5m": test_extra, "test_missing_5m": test_missing,
            },
        )
    else:
        add_check("loco_holdout_5m_zero_train_val_5m_and_test_is_all_5m", False, "loco_holdout_5m 未成功加载")

    # ---- 5. lodo_holdout_digit4：train/val 零 4 号；test 严格全部 4 号 ----
    lodo = loaded.get("lodo_holdout_digit4")
    if lodo is not None:
        splits = lodo["splits"]
        train_ids = set(splits.get("train", []) or [])
        val_ids = set(splits.get("val", []) or [])
        test_ids = set(splits.get("test", []) or [])
        d4_ids = {str(r["frame_id"]) for r in records if int(r["digit"]) == 4}
        train_d4 = len(train_ids & d4_ids)
        val_d4 = len(val_ids & d4_ids)
        test_extra = len(test_ids - d4_ids)
        test_missing = len(d4_ids - test_ids)
        ok = (train_d4 == 0 and val_d4 == 0 and test_extra == 0 and test_missing == 0 and len(d4_ids) > 0)
        add_check(
            "lodo_holdout_digit4_zero_train_val_d4_and_test_is_all_d4",
            ok,
            f"digit=4 总帧数={len(d4_ids)}；train 中 4 号={train_d4}，val 中 4 号={val_d4}，"
            f"test 非 4 号={test_extra}，test 缺失 4 号={test_missing}",
            {
                "d4_total": len(d4_ids), "train_has_d4": train_d4, "val_has_d4": val_d4,
                "test_non_d4": test_extra, "test_missing_d4": test_missing,
            },
        )
    else:
        add_check("lodo_holdout_digit4_zero_train_val_d4_and_test_is_all_d4", False, "lodo_holdout_digit4 未成功加载")

    # ---- 6. gold_seed_candidates：仅来自 video_holdout 有效帧 + 覆盖 24 桶 + 困难比例 >= 40% ----
    vh_union_ids: Set[str] = set()
    vh_split_of: Dict[str, str] = {}
    if vh is not None:
        for sname in ("train", "val", "test"):
            for fid in (vh["splits"].get(sname, []) or []):
                vh_union_ids.add(str(fid))
                vh_split_of[str(fid)] = sname
    vh_dropped_ids: Set[str] = (set(by_id.keys()) - vh_union_ids) if vh is not None else set()
    gold = _load_split_obj("gold_seed_candidates")
    present_buckets_gold = {
        bucket_key_str((str(r["setup"]), str(r["color"]), int(r["digit"])))
        for r in records
    }
    if gold is not None and isinstance(gold.get("items"), list):
        items = gold["items"]
        gold_ids = gold["splits"].get("gold", [])
        covered = {
            bucket_key_str((str(it["setup"]), str(it["color"]), int(it["digit"])))
            for it in items
        }
        hard_count = sum(1 for it in items if bool(it.get("is_hard")))
        hard_frac = (hard_count / len(items)) if items else 0.0
        expected_count = (
            min(int(gold_requested), len(vh_union_ids)) if vh is not None
            else min(int(gold_requested), len(records))
        )
        problems: List[str] = []
        if len(items) != expected_count:
            problems.append(f"样本数 {len(items)} != 期望 {expected_count}")
        if len(set(gold_ids)) != len(gold_ids) or len(gold_ids) != len(items):
            problems.append("gold 列表与 items 数量/唯一性不一致")
        if any(i not in by_id for i in gold_ids):
            problems.append("gold 含 manifest 外 frame_id")
        if vh is not None:
            outside_valid = [str(i) for i in gold_ids if str(i) not in vh_union_ids]
            if outside_valid:
                problems.append(f"{len(outside_valid)} 个 gold 帧不在 video_holdout 有效帧集内")
        tag_counts: Counter = Counter()
        bad_tag = 0
        for it in items:
            tag = it.get("video_holdout_split")
            fid = str(it.get("frame_id"))
            if tag not in ("train", "val", "test"):
                bad_tag += 1
                continue
            tag_counts[str(tag)] += 1
            if vh is not None and vh_split_of.get(fid) != tag:
                bad_tag += 1
        if bad_tag:
            problems.append(f"{bad_tag} 个 item 的 video_holdout_split 缺失/非法/与 video_holdout 不一致")
        missing_buckets = sorted(present_buckets_gold - covered)
        if missing_buckets:
            problems.append(f"未覆盖桶: {missing_buckets}")
        if hard_frac + 1e-9 < 0.4:
            problems.append(f"困难切片比例 {hard_frac:.4f} < 0.40")
        ok = len(problems) == 0
        add_check(
            "gold_seed_candidates_cover_24_buckets_and_hard_ge_40pct",
            ok,
            f"候选数={len(items)}（期望 {expected_count}），覆盖桶={len(covered)}/{len(present_buckets_gold)}，"
            f"困难切片={hard_count} ({hard_frac*100:.1f}%)，"
            f"video_holdout_split 分布={dict(sorted(tag_counts.items()))}"
            + ("" if ok else f"；问题: {'；'.join(problems)}"),
            {
                "count": len(items), "expected_count": expected_count,
                "buckets_covered": len(covered), "buckets_present": len(present_buckets_gold),
                "hard_count": hard_count, "hard_fraction": round(hard_frac, 4),
                "by_video_holdout_split": dict(sorted(tag_counts.items())),
            },
        )
    else:
        add_check(
            "gold_seed_candidates_cover_24_buckets_and_hard_ge_40pct",
            False,
            "gold_seed_candidates 划分文件缺失或格式错误",
        )

    # ---- 6b. gold_seed_candidates 中零帧落入 video_holdout 的隔离带丢弃集合 ----
    if gold is not None and isinstance(gold.get("items"), list) and vh is not None:
        gold_item_ids = {str(it.get("frame_id")) for it in gold["items"]}
        gold_list_ids = {str(x) for x in (gold["splits"].get("gold") or [])}
        gold_all_ids = gold_item_ids | gold_list_ids
        overlap = gold_all_ids & vh_dropped_ids
        outside_valid_gold = gold_all_ids - vh_union_ids
        ok = len(overlap) == 0 and len(outside_valid_gold) == 0 and len(gold_all_ids) > 0
        add_check(
            "gold_seed_candidates_zero_guard_dropped_frames",
            ok,
            f"video_holdout guard_dropped 总帧数={len(vh_dropped_ids)}；gold 命中隔离带废帧={len(overlap)}；"
            f"gold 落在有效帧集外={len(outside_valid_gold)}",
            {
                "guard_dropped_total": len(vh_dropped_ids),
                "overlap_count": len(overlap),
                "overlap_sample": sorted(overlap)[:10],
                "outside_valid_count": len(outside_valid_gold),
            },
        )
    else:
        add_check(
            "gold_seed_candidates_zero_guard_dropped_frames",
            False,
            "gold_seed_candidates 或 video_holdout 划分文件缺失或格式错误",
        )

    # ---- 7. preview_grid.jpg ----
    preview_path = out_dir / "preview_grid.jpg"
    preview_ok = False
    preview_summary = ""
    preview_details: Dict[str, Any] = {}
    try:
        if preview_path.is_file() and preview_path.stat().st_size > 0:
            from PIL import Image  # type: ignore
            with Image.open(preview_path) as im:
                w, h = im.size
                im.verify()
            preview_ok = w > 0 and h > 0
            preview_summary = f"preview_grid.jpg 存在且可读，尺寸={w}x{h}，大小={preview_path.stat().st_size} bytes"
            preview_details = {"width": w, "height": h, "size_bytes": preview_path.stat().st_size}
        else:
            preview_summary = "preview_grid.jpg 不存在或为空文件"
    except Exception as e:
        preview_summary = f"preview_grid.jpg 校验失败: {type(e).__name__}: {e}"
    add_check("preview_grid_valid", preview_ok, preview_summary, preview_details or None)

    report = {
        "tool_version": TOOL_VERSION,
        "passed": len(failures) == 0,
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "checks_failed": len(failures),
        "failures": failures,
        "guard_buffer_sec": float(guard_sec),
        "gold_requested": int(gold_requested),
        "checks": checks,
    }
    return report, failures


# ---------------------------------------------------------------------------
# 划分 + 校验 + 拼图 总入口
# ---------------------------------------------------------------------------

def run_splits_validation_preview(
    records: List[Dict[str, Any]],
    out_dir: Path,
    seed: int,
    guard_sec: float,
    gold_count: int,
) -> None:
    split_dir = out_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    by_id = {str(r["frame_id"]): r for r in records}
    print("[splits] 生成防泄漏多维划分...", flush=True)
    vh = finalize_split_object(build_video_holdout(records, seed, guard_sec), by_id)
    loco = finalize_split_object(build_loco_holdout(records, seed, guard_sec), by_id)
    lodo = finalize_split_object(build_lodo_holdout(records, seed, guard_sec), by_id)
    vh_split_map: Dict[str, str] = {}
    for sname in ("train", "val", "test"):
        for fid in vh["splits"][sname]:
            vh_split_map[fid] = sname
    gold = build_gold_candidates(records, gold_count, seed, vh_split_map)
    for obj in (vh, loco, lodo, gold):
        write_split_bundle(split_dir, obj)
    print(
        "[splits] video_holdout: "
        + ", ".join(f"{k}={vh['summary'][k]['frames']}" for k in ("train", "val", "test"))
        + f"；loco_holdout_5m: train={loco['summary']['train']['frames']} val={loco['summary']['val']['frames']} test={loco['summary']['test']['frames']}"
        + f"；lodo_holdout_digit4: train={lodo['summary']['train']['frames']} val={lodo['summary']['val']['frames']} test={lodo['summary']['test']['frames']}"
        + f"；gold: count={gold['count']} hard={gold['summary']['gold']['hard_fraction']*100:.1f}%",
        flush=True,
    )
    preview_info = build_preview_grid(records, out_dir, seed)
    print(f"[preview] 4x4 拼图 -> {out_dir / preview_info['preview_path']}（{len(preview_info['items'])} 帧）", flush=True)
    report, failures = validate_pipeline(out_dir, guard_sec, gold_count)
    report["preview"] = preview_info
    write_json_atomic(split_dir / "validation_report.json", report)
    if failures:
        raise ValidationError("\n".join(failures))
    print(
        f"[validate] 全部 {report['checks_total']} 项断言通过 -> {split_dir / 'validation_report.json'}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    default_workers = min(8, os.cpu_count() or 1)
    p = argparse.ArgumentParser(
        description=(
            "RoboMaster 点阵屏幕装甲板：视频体检 + 运动自适应抽帧 + 防泄漏多维划分 + 完整性校验"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"),
                   help="原始视频根目录（<机位配置>/<红方|蓝方>/<N号>/<视频>.mp4）")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/keyframes"),
                   help="输出目录（frames/、manifest.jsonl、splits/、dataset_audit.*、preview_grid.jpg 等）")
    p.add_argument("--target-frames", type=int, default=6000,
                   help="抽帧总目标帧数（按 24 个 (setup,color,digit) 桶均衡分配配额）")
    p.add_argument("--audit-only", action="store_true",
                   help="仅做解码探测与编码/ISP 体检，不抽帧")
    p.add_argument("--splits-only", action="store_true",
                   help="跳过体检与抽帧，仅基于已有 manifest.jsonl 重建划分/校验/拼图")
    p.add_argument("--seed", type=int, default=42, help="随机种子（划分/配额余数/分层抽样/拼图）")
    p.add_argument("--workers", type=int, default=default_workers, help="多进程并行 worker 数")
    p.add_argument("--decode-threads", type=int, default=0,
                   help="每个 worker 的 FFmpeg 解码线程数；0 表示自动（cpu_count // workers，上限 4）")
    p.add_argument("--backend", choices=["auto", "pyav", "decord", "cv2", "ffmpeg"], default="auto",
                   help="视频解码后端；auto 按 pyav→decord→cv2→ffmpeg 顺序严格探测")
    p.add_argument("--ext", choices=["jpg", "png"], default="jpg", help="抽帧输出图片格式")
    p.add_argument("--jpeg-quality", type=int, default=95, help="JPEG 编码质量 (1-100)")
    p.add_argument("--motion-thresh", type=float, default=2.0,
                   help="运动触发阈值（30fps 归一化口径：灰度平均绝对差 + 0.5*255*红蓝掩膜翻转比例）；"
                        "默认自适应模式下作为参考值并按配额微调有效阈值，--strict-threshold 时严格使用")
    p.add_argument("--min-gap", type=float, default=0.08, help="同一视频相邻选中帧的最小时间间隔（秒）")
    p.add_argument("--max-gap", type=float, default=0.5, help="强制采样最大间隔（秒），静止段也保证覆盖")
    p.add_argument("--strict-threshold", action="store_true",
                   help="严格使用 --motion-thresh 触发（不按配额自适应调整阈值；可能少于目标帧数）")
    p.add_argument("--rescan", action="store_true", help="忽略已有运动扫描缓存，强制重新扫描")
    p.add_argument("--gold-count", type=int, default=500, help="gold_seed_candidates 人工精标候选数量")
    p.add_argument("--guard-sec", type=float, default=3.0,
                   help="单视频时间块划分时相邻不同 split 的最小隔离带（秒，必须 >= 3.0）")
    return p


def validate_cli_args(args: argparse.Namespace) -> None:
    if args.target_frames <= 0:
        raise PrepareError("--target-frames 必须 > 0")
    if args.workers <= 0:
        raise PrepareError("--workers 必须 >= 1")
    if args.decode_threads < 0:
        raise PrepareError("--decode-threads 必须 >= 0")
    if not (1 <= args.jpeg_quality <= 100):
        raise PrepareError("--jpeg-quality 必须在 1..100 之间")
    if args.min_gap <= 0:
        raise PrepareError("--min-gap 必须 > 0")
    if args.max_gap <= 0 or args.max_gap < args.min_gap:
        raise PrepareError("--max-gap 必须 >= --min-gap > 0")
    if not math.isfinite(args.motion_thresh):
        raise PrepareError("--motion-thresh 必须是有限数值")
    if args.gold_count <= 0:
        raise PrepareError("--gold-count 必须 > 0")
    if args.guard_sec < 3.0:
        raise PrepareError("--guard-sec 必须 >= 3.0 秒（防时间泄漏红线）")
    if args.audit_only and args.splits_only:
        raise PrepareError("--audit-only 与 --splits-only 不能同时使用")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_cli_args(args)
        out_dir = args.out_dir.resolve()

        # ---------------- --splits-only ----------------
        if args.splits_only:
            records = load_manifest(out_dir / "manifest.jsonl")
            if not records:
                raise PrepareError(f"manifest.jsonl 为空: {out_dir / 'manifest.jsonl'}")
            print(f"[splits-only] 读取 manifest: {len(records)} 帧 -> 重建划分/校验/拼图", flush=True)
            run_splits_validation_preview(records, out_dir, args.seed, args.guard_sec, args.gold_count)
            return 0

        data_dir = args.data_dir.resolve()
        videos = discover_videos(data_dir)
        n_buckets = len({v.bucket for v in videos})
        print(f"[discover] 发现 {len(videos)} 个视频，覆盖 {n_buckets}/24 个 (setup,color,digit) 桶", flush=True)

        # ---------------- 严格解码探测 ----------------
        backend, attempts = detect_decoder(videos[0].path, preferred=args.backend)
        print(f"[decoder] 使用解码后端: {backend.name}（{attempts[-1].reason}）", flush=True)
        for att in attempts[:-1]:
            print(f"[decoder] 已跳过 {att.backend}: {att.reason}", flush=True)

        # ---------------- 模块 A：体检 ----------------
        print("[audit] 读取视频编码 / 像素格式 / 弱标签元数据...", flush=True)
        audit = build_audit(videos, backend, backend.name, attempts, data_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out_dir / "dataset_audit.json", audit)
        _atomic_write_text(out_dir / "dataset_audit.md", render_audit_md(audit))
        enc = audit["encoding_summary"]
        print(
            f"[audit] {audit['n_videos']} 视频 / {audit['total_frames']} 帧 / {audit['total_duration_sec']:.1f}s / "
            f"{audit['total_size_mb']:.1f} MB；像素格式={enc['by_pix_fmt_video_count']}，"
            f"4:2:0 半采样={enc['chroma_half_sampled_video_count']}/{audit['n_videos']}；"
            f"已写出 dataset_audit.json 与 dataset_audit.md",
            flush=True,
        )
        if audit["warnings"]:
            for w in audit["warnings"]:
                print(f"[audit][WARN] {w}", flush=True)
        if args.audit_only:
            print("[audit-only] 体检完成，未抽帧。", flush=True)
            return 0

        # ---------------- 模块 B：扫描 + 选帧 + 抽取 ----------------
        workers = max(1, min(int(args.workers), len(videos)))
        if args.decode_threads > 0:
            decode_threads = int(args.decode_threads)
        else:
            decode_threads = max(1, min(4, (os.cpu_count() or 4) // max(1, int(args.workers))))
        audit_by_key = {e["video_key"]: e for e in audit["videos"]}
        scans = run_scan_phase(
            videos, audit_by_key, backend.name, out_dir, workers, decode_threads, args.rescan,
        )
        plan, selections = build_selection_plan(
            videos, scans, args.target_frames, args.min_gap, args.max_gap,
            args.motion_thresh, args.strict_threshold, args.seed,
        )
        write_json_atomic(out_dir / "selection_plan.json", plan)
        n_buckets_sel = sum(1 for b in plan["buckets"].values() if b["selected"] > 0)
        print(
            f"[select] 选中 {plan['total_selected']} 帧 / 目标 {args.target_frames} "
            f"（min_gap 容量上限 {plan['total_capacity_min_gap']}），覆盖 {n_buckets_sel}/24 桶；"
            f"计划 -> {out_dir / 'selection_plan.json'}",
            flush=True,
        )
        if plan["total_selected"] <= 0:
            raise PrepareError("选定帧数为 0：请检查 --target-frames / --motion-thresh / 扫描结果")
        if plan["total_selected"] < args.target_frames:
            print(
                f"[select][WARN] 实际选中 {plan['total_selected']} < 目标 {args.target_frames}"
                "（可能受 min_gap 容量或 --strict-threshold 限制）",
                flush=True,
            )

        records, extract_report = run_extract_phase(
            videos, scans, selections, out_dir, backend.name, workers, decode_threads,
            args.ext, args.jpeg_quality,
        )
        extract_report["selection_total"] = int(plan["total_selected"])
        extract_report["target_frames"] = int(args.target_frames)
        write_json_atomic(out_dir / "extraction_report.json", extract_report)

        # ---------------- 模块 C + D ----------------
        run_splits_validation_preview(records, out_dir, args.seed, args.guard_sec, args.gold_count)
        print(
            f"[done] 总帧数={len(records)}；输出目录={out_dir}\n"
            f"       manifest.jsonl / datasets_audit(dataset_audit.json|md) / selection_plan.json / "
            f"extraction_report.json / splits/* / preview_grid.jpg",
            flush=True,
        )
        return 0
    except DecoderUnavailableError as e:
        print(
            "\n[ERROR] 视频解码环境不可用，已中止（未生成任何帧或空数据集）。\n",
            file=sys.stderr,
        )
        print(str(e), file=sys.stderr)
        return 2
    except ValidationError as e:
        print("\n[ERROR] 完整性校验失败：\n" + str(e), file=sys.stderr)
        return 3
    except PrepareError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
