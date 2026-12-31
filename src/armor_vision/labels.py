# -*- coding: utf-8 -*-
"""Shared label dictionaries / canonical schema for ArmorVision Stage 1 + Stage 2.

All modules (dataset export, training, evaluation) import label definitions from here
to guarantee label-id consistency across Stage 1 (YOLO-Pose) and Stage 2 (multi-task).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Stage 2 decoupled multi-task label spaces
# ---------------------------------------------------------------------------

IDENTITY_NAMES: List[str] = ["d1", "d2", "d3", "d4", "d5", "d7", "outpost", "base", "unknown"]
IDENTITY_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(IDENTITY_NAMES)}

COLOR_NAMES: List[str] = ["red", "blue", "grey_off"]
COLOR_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(COLOR_NAMES)}

VALIDITY_NAMES: List[str] = ["background", "armor"]
VALIDITY_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(VALIDITY_NAMES)}

READABILITY_NAMES: List[str] = ["unreadable", "readable"]
READABILITY_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(READABILITY_NAMES)}

DISPLAY_NAMES: List[str] = ["normal", "off", "flash", "unknown"]
DISPLAY_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(DISPLAY_NAMES)}

ORIENTATION_NAMES: List[str] = ["0deg", "90deg", "180deg", "270deg"]
ORIENTATION_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(ORIENTATION_NAMES)}

DIGIT_TO_IDENTITY: Dict[int, str] = {1: "d1", 2: "d2", 3: "d3", 4: "d4", 5: "d5", 7: "d7"}

# Stage 1 YOLO-Pose class dictionaries
STAGE1_AGNOSTIC_NAMES: List[str] = ["red", "blue", "grey_off"]  # 0=red, 1=blue, 2=grey_off
STAGE1_JOINT_NAMES: List[str] = [f"{c}_{ident}" for c in COLOR_NAMES for ident in IDENTITY_NAMES]
assert len(STAGE1_AGNOSTIC_NAMES) == 3
assert len(STAGE1_JOINT_NAMES) == 3 * 9

# Four-point canonical order: P0=TL, P1=TR, P2=BR, P3=BL (clockwise in image coords).
# Horizontal flip permutes TL<->TR and BL<->BR.
KPT_FLIP_IDX: List[int] = [1, 0, 3, 2]
KPT_SHAPE: List[int] = [4, 3]
KEYPOINT_NAMES: List[str] = ["P0_TL", "P1_TR", "P2_BR", "P3_BL"]

# Split / leakage guards
SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")
SUPPORTED_SPLITS: Tuple[str, ...] = ("video_holdout", "loco_holdout_5m", "lodo_holdout_digit4")
GUARD_SEC_MIN: float = 3.0

_LABEL_RE = re.compile(r"^(red|blue|grey_off)[_\-]?(.+)$")


def identity_from_digit(digit: Any) -> str:
    """Map a digit integer/string (1,3,4,7,...) or a name to canonical identity name."""
    if isinstance(digit, str):
        s = digit.strip().lower()
        if s in IDENTITY_TO_ID:
            return s
        if s.startswith("d") and s[1:].isdigit():
            return DIGIT_TO_IDENTITY.get(int(s[1:]), "unknown")
        if s.isdigit():
            return DIGIT_TO_IDENTITY.get(int(s), "unknown")
        return s if s in IDENTITY_TO_ID else "unknown"
    try:
        return DIGIT_TO_IDENTITY.get(int(digit), "unknown")
    except Exception:
        return "unknown"


def parse_stage1_label(label: str) -> Tuple[str, str]:
    """Parse a LabelMe/gold label like 'red_d3' / 'blue_d1' -> (color_name, identity_name)."""
    s = str(label).strip().lower()
    m = _LABEL_RE.match(s)
    if not m:
        raise ValueError(f"无法解析标签: {label!r}（期望如 red_d3 / blue_d1）")
    color = m.group(1)
    ident = identity_from_digit(m.group(2))
    if ident not in IDENTITY_TO_ID:
        raise ValueError(f"无法解析身份标签: {label!r}")
    return color, ident


def stage1_class_id(mode: str, color_name: str, identity_name: str) -> int:
    """Return YOLO class id for the chosen Stage 1 mode."""
    if color_name not in COLOR_TO_ID:
        raise ValueError(f"未知颜色: {color_name}")
    if mode == "stage1_agnostic":
        return COLOR_TO_ID[color_name]
    if mode == "joint":
        if identity_name not in IDENTITY_TO_ID:
            raise ValueError(f"未知身份: {identity_name}")
        return COLOR_TO_ID[color_name] * len(IDENTITY_NAMES) + IDENTITY_TO_ID[identity_name]
    raise ValueError(f"未知 Stage1 mode: {mode}（支持 stage1_agnostic / joint）")


def stage1_names(mode: str) -> List[str]:
    if mode == "stage1_agnostic":
        return list(STAGE1_AGNOSTIC_NAMES)
    if mode == "joint":
        return list(STAGE1_JOINT_NAMES)
    raise ValueError(f"未知 Stage1 mode: {mode}")


def norm_identity_name(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, (int,)):
        return identity_from_digit(value)
    s = str(value).strip().lower()
    if s in IDENTITY_TO_ID:
        return s
    if s.isdigit():
        return identity_from_digit(int(s))
    return identity_from_digit(s)


def norm_color_name(value: Any) -> str:
    if value is None:
        return "grey_off"
    s = str(value).strip().lower()
    if s in COLOR_TO_ID:
        return s
    if s in ("gray", "grey", "off", "grey/off"):
        return "grey_off"
    return s if s in COLOR_TO_ID else "grey_off"


def norm_validity(value: Any) -> int:
    if isinstance(value, (bool, int)):
        return 1 if int(value) else 0
    s = str(value).strip().lower()
    if s in VALIDITY_TO_ID:
        return VALIDITY_TO_ID[s]
    if s in ("1", "true", "yes", "pos", "positive"):
        return 1
    return 0


def norm_readability(value: Any) -> int:
    if isinstance(value, (bool, int)):
        return 1 if int(value) else 0
    s = str(value).strip().lower()
    if s in READABILITY_TO_ID:
        return READABILITY_TO_ID[s]
    if s in ("1", "true", "yes"):
        return 1
    return 0


def norm_display(value: Any) -> int:
    if isinstance(value, (int,)):
        return int(value) if int(value) in range(len(DISPLAY_NAMES)) else DISPLAY_TO_ID["unknown"]
    s = str(value).strip().lower()
    return DISPLAY_TO_ID.get(s, DISPLAY_TO_ID["unknown"])


def norm_orientation(value: Any) -> int:
    if isinstance(value, (int,)):
        return int(value) if int(value) in range(len(ORIENTATION_NAMES)) else 0
    s = str(value).strip().lower()
    if s in ORIENTATION_TO_ID:
        return ORIENTATION_TO_ID[s]
    if s.replace(" ", "") in ("0", "0°"):
        return 0
    return 0


def stage1_class_names_for_mode(mode: str) -> List[str]:
    return stage1_names(mode)
