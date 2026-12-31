#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 YOLO-Pose trainer wrapper with E0/E1/E2 presets, safety locks and dry-run.

Presets:
    e0 : 640x640  joint             (E0 single-stage baseline)
    e1 : 896x672  joint             (E1 4:3 zero-letterbox input, joint class)
    e2 : 896x672  stage1_agnostic   (E2 main plan: color-only Stage 1 + Stage 2)

Safety augmentation locks (always enforced):
    flipud=0.0, fliplr=0.5, degrees=20.0 (<= +-25 deg), hsv_h=0.015
Horizontal flip keypoint permutation is declared in dataset.yaml as flip_idx: [1, 0, 3, 2].

Usage:
    # dry-run: validates dataset.yaml, model structure (4 keypoints), kpt indices/flip map
    .venv/bin/python tools/train_stage1.py --exp e2 \
        --data datasets/stage1_stage1_agnostic_video_holdout/dataset.yaml --dry-run
    # real training (requires torch + ultralytics)
    .venv/bin/python tools/train_stage1.py --exp e2 \
        --data datasets/stage1_stage1_agnostic_video_holdout/dataset.yaml \
        --model yolo26n-pose.pt --epochs 100 --batch 16
    # static-shape ONNX export
    .venv/bin/python tools/export_stage1_onnx.py --exp e2 \
        --model yolo26n-pose.pt --out runs/stage1/e2_static.onnx
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from armor_vision.labels import (
    IDENTITY_NAMES,
    KPT_FLIP_IDX,
    KPT_SHAPE,
    STAGE1_AGNOSTIC_NAMES,
    STAGE1_JOINT_NAMES,
    stage1_names,
)

TOOL_VERSION = "0.3.0"

EXP_PRESETS: Dict[str, Dict[str, Any]] = {
    "e0": {
        "imgsz": [640, 640],
        "mode": "joint",
        "description": "E0: 640x640 joint color x digit single-stage baseline",
    },
    "e1": {
        "imgsz": [896, 672],
        "mode": "joint",
        "description": "E1: 896x672 (4:3 zero-letterbox) joint single-stage baseline",
    },
    "e2": {
        "imgsz": [896, 672],
        "mode": "stage1_agnostic",
        "description": "E2: 896x672 stage1_agnostic (color only) + Stage 2 48x48 multi-task",
    },
}

# Mandatory safety augmentation parameters (checked by dry-run / tests)
SAFETY_AUG: Dict[str, Any] = {
    "flipud": 0.0,
    "fliplr": 0.5,
    "degrees": 20.0,
    "hsv_h": 0.015,
}
SAFETY_DEGREES_LIMIT = 25.0


def build_train_imgsz_kwargs(exp: str, preset: Dict[str, Any]) -> Dict[str, Any]:
    """Arguments passed to ``model.train()`` for input resolution.

    Ultralytics' ``check_imgsz(..., max_dim=1)`` collapses a 2-element list to its max
    side, so for the 4:3 presets e1/e2 we pass a single integer ``imgsz=896`` (max side)
    together with ``rect=True`` so batches preserve the 4:3 aspect ratio instead of
    silently distorting/letterboxing to 896x896. Static ONNX export keeps the exact
    4:3 shape [1, 3, 672, 896] via ``export_stage1_onnx.py`` (preset["imgsz"]).
    """
    w, h = [int(v) for v in preset["imgsz"]]
    out: Dict[str, Any] = {"imgsz": int(max(w, h))}
    out["rect"] = bool(exp in ("e1", "e2"))
    return out
EXPECTED_FLIP_IDX = [1, 0, 3, 2]
EXPECTED_KPT_SHAPE = [4, 3]


def check_training_dependencies(require_ultralytics: bool = True) -> List[str]:
    """Return list of missing packages; prints actionable install guidance."""
    missing: List[str] = []
    try:
        import torch  # noqa: F401
    except Exception:
        missing.append("torch")
    if require_ultralytics:
        try:
            import ultralytics  # noqa: F401
        except Exception:
            missing.append("ultralytics")
    if missing:
        print(
            "[deps] 缺少训练依赖: " + ", ".join(missing) + "\n"
            "  请执行: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
            "          pip install ultralytics onnx onnxruntime pyyaml\n"
            "  （完整清单见 requirements_train.txt）",
            file=sys.stderr,
        )
    return missing


def resolve_dataset_yaml(path: Path) -> Path:
    p = Path(path)
    if p.is_dir():
        p = p / "dataset.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"dataset.yaml 不存在: {p}")
    return p


def validate_dataset_yaml(yaml_path: Path, data_only: bool = False) -> Dict[str, Any]:
    """Validate dataset.yaml keys and YOLO-Pose label files."""
    yaml_path = resolve_dataset_yaml(yaml_path)
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"dataset.yaml 内容不是字典: {yaml_path}")
    errors: List[str] = []
    for key in ("path", "train", "val", "test", "nc", "names", "kpt_shape", "flip_idx"):
        if key not in cfg:
            errors.append(f"缺少必需字段: {key}")
    if errors:
        raise ValueError(f"dataset.yaml 校验失败: {errors}")
    if list(cfg["kpt_shape"]) != EXPECTED_KPT_SHAPE:
        raise ValueError(f"kpt_shape 必须为 {EXPECTED_KPT_SHAPE}，实际 {cfg['kpt_shape']}")
    if [int(x) for x in cfg["flip_idx"]] != EXPECTED_FLIP_IDX:
        raise ValueError(f"flip_idx 必须为 {EXPECTED_FLIP_IDX}（水平翻转 TL<->TR, BL<->BR），实际 {cfg['flip_idx']}")
    nc = int(cfg["nc"])
    names = cfg["names"]
    if isinstance(names, dict):
        names_list = [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
    elif isinstance(names, list):
        names_list = [str(x) for x in names]
    else:
        raise ValueError("names 必须为 list 或 dict")
    if len(names_list) != nc:
        raise ValueError(f"names 长度 {len(names_list)} != nc={nc}")
    # infer mode from class names
    if names_list == STAGE1_AGNOSTIC_NAMES:
        inferred_mode = "stage1_agnostic"
    elif names_list == STAGE1_JOINT_NAMES:
        inferred_mode = "joint"
    else:
        inferred_mode = "unknown"
    root = Path(cfg["path"])
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    counts: Dict[str, Any] = {}
    label_files_total = 0
    lines_total = 0
    for split_key in ("train", "val", "test"):
        rel = cfg[split_key]
        img_dir = root / rel
        label_dir = root / str(rel).replace("images", "labels")
        if not img_dir.is_dir():
            errors.append(f"images 目录不存在: {img_dir}")
        if not label_dir.is_dir():
            errors.append(f"labels 目录不存在: {label_dir}")
        n_img = len([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]) if img_dir.is_dir() else 0
        n_lbl = len(list(label_dir.glob("*.txt"))) if label_dir.is_dir() else 0
        lines = 0
        if label_dir.is_dir():
            for lf in sorted(label_dir.glob("*.txt")):
                label_files_total += 1
                txt = lf.read_text(encoding="utf-8").strip()
                if not txt:
                    errors.append(f"发现空标签文件（禁止负样本误导出）: {lf}")
                    continue
                for li, line in enumerate(txt.splitlines(), 1):
                    toks = line.split()
                    if len(toks) != 17:
                        errors.append(f"{lf.name}:{li} 应为 17 个 token（cls+4bbox+4*3kpt），实际 {len(toks)}")
                        continue
                    cls_id = int(float(toks[0]))
                    if not (0 <= cls_id < nc):
                        errors.append(f"{lf.name}:{li} cls={cls_id} 超出 nc={nc}")
                    vals = [float(x) for x in toks[1:]]
                    if any(v < -1e-6 or v > 1.0 + 1e-6 for v in vals[:4]):
                        errors.append(f"{lf.name}:{li} bbox 未归一化")
                    for k in range(4):
                        x, y, v = vals[4 + 3 * k], vals[4 + 3 * k + 1], vals[4 + 3 * k + 2]
                        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                            errors.append(f"{lf.name}:{li} kpt{k} 越界 ({x},{y})")
                        if abs(v - 2.0) > 1e-6:
                            errors.append(f"{lf.name}:{li} kpt{k} v={v} != 2")
                    lines += 1
        counts[split_key] = {"images": n_img, "labels": n_lbl, "instances": lines}
        lines_total += lines
        if n_img != n_lbl:
            errors.append(f"split={split_key} images({n_img}) != labels({n_lbl})")
    if lines_total <= 0:
        errors.append("整个数据集没有任何标注行")
    if errors:
        raise ValueError("dataset.yaml / labels 校验失败:\n  - " + "\n  - ".join(errors[:20]))
    return {
        "yaml_path": str(yaml_path.resolve()),
        "root": str(root),
        "nc": nc,
        "names": names_list,
        "inferred_mode": inferred_mode,
        "kpt_shape": list(cfg["kpt_shape"]),
        "flip_idx": [int(x) for x in cfg["flip_idx"]],
        "split_counts": counts,
        "label_files": label_files_total,
        "instances": lines_total,
    }


def check_flip_keypoint_mapping() -> Dict[str, Any]:
    """Self-check horizontal flip permutation [1,0,3,2] on canonical TL,TR,BR,BL quad."""
    quad = [
        [0.20, 0.20],  # P0 TL
        [0.80, 0.20],  # P1 TR
        [0.80, 0.80],  # P2 BR
        [0.20, 0.80],  # P3 BL
    ]
    # horizontal mirror x -> 1 - x, then permute with flip_idx
    mirrored = [[1.0 - x, y] for x, y in quad]
    perm = list(KPT_FLIP_IDX)
    flipped = [mirrored[perm[i]] for i in range(4)]
    expected = [[0.20, 0.20], [0.80, 0.20], [0.80, 0.80], [0.20, 0.80]]
    ok_order = all(
        abs(flipped[i][0] - expected[i][0]) < 1e-9 and abs(flipped[i][1] - expected[i][1]) < 1e-9
        for i in range(4)
    )
    # Also verify the ordering is canonical clockwise TL,TR,BR,BL
    def signed_area(pts: Sequence[Sequence[float]]) -> float:
        return 0.5 * sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))

    ok_area = signed_area(flipped) > 0.0
    ok = bool(ok_order and ok_area and perm == EXPECTED_FLIP_IDX)
    if not ok:
        raise AssertionError(f"水平翻转关键点置换自检失败: perm={perm} flipped={flipped}")
    return {
        "flip_idx": perm,
        "flipped_quad_after_mirror_and_perm": flipped,
        "expected_canonical_TL_TR_BR_BL": expected,
        "signed_area_positive_clockwise": bool(ok_area),
        "passed": True,
    }


def _find_pkg_pose_yaml(model_arg: str) -> Optional[str]:
    try:
        import ultralytics
        root = Path(ultralytics.__file__).resolve().parent / "cfg" / "models"
    except Exception:
        return None
    name = os.path.basename(str(model_arg))
    m = name.lower().replace(".pt", "").replace(".yaml", "")
    # e.g. yolo11n-pose -> yolo11-pose.yaml ; yolo26n-pose -> yolo26-pose.yaml
    for cand in (
        f"yolo26-pose.yaml" if "26" in m else "",
        f"yolo11-pose.yaml" if "11" in m else "",
        "yolo26-pose.yaml", "yolo11-pose.yaml",
    ):
        if not cand:
            continue
        matches = list(root.rglob(cand))
        if matches:
            return str(matches[0])
    return None


def inspect_model_structure(model_arg: str, nc: int, dataset_mode: str) -> Dict[str, Any]:
    """Instantiate / inspect the pose model and rebuild its head for 4 keypoints."""
    from ultralytics import YOLO
    from ultralytics.nn.tasks import PoseModel

    info: Dict[str, Any] = {
        "requested_model": str(model_arg),
        "pretrained_loaded": False,
        "fallback_from_yaml": False,
        "messages": [],
    }
    model_yaml: Optional[Dict[str, Any]] = None
    pretrained_state: Optional[Dict[str, Any]] = None
    yolo = None
    try:
        yolo = YOLO(str(model_arg))
        if getattr(yolo, "task", None) != "pose":
            raise ValueError(f"模型任务不是 pose: {yolo.task}")
        m = yolo.model
        info["pretrained_loaded"] = True
        info["pretrained_task"] = str(yolo.task)
        info["pretrained_kpt_shape"] = list(getattr(m, "kpt_shape", []))
        info["pretrained_nc"] = int(getattr(m, "nc", -1))
        model_yaml = copy.deepcopy(getattr(m, "yaml", {}))
        pretrained_state = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    except Exception as e:
        info["messages"].append(f"无法加载/下载预训练权重 {model_arg}: {type(e).__name__}: {e}")
        cfg_path = _find_pkg_pose_yaml(str(model_arg))
        if cfg_path is None:
            raise RuntimeError(f"无法加载模型 {model_arg} 且找不到对应 ultralytics pose yaml 配置") from e
        model_yaml = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        info["fallback_from_yaml"] = True
        info["fallback_yaml"] = cfg_path
        # infer scale letter n/s/m/l/x from name
        base = os.path.basename(str(model_arg)).lower()
        for sc in ("n", "s", "m", "l", "x"):
            if f"{sc}-pose" in base or base.startswith(f"yolo11{sc}") or base.startswith(f"yolo26{sc}"):
                model_yaml["scale"] = sc
                break
    if model_yaml is None:
        raise RuntimeError("无法获取模型配置 yaml")
    cfg = copy.deepcopy(model_yaml)
    cfg["nc"] = int(nc)
    cfg["kpt_shape"] = list(KPT_SHAPE)
    cfg.pop("yaml_file", None)
    custom = PoseModel(cfg, ch=3, nc=int(nc), data_kpt_shape=list(KPT_SHAPE), verbose=False)
    loaded_keys = 0
    skipped_keys = 0
    if pretrained_state is not None:
        new_state = custom.state_dict()
        matched = {}
        for k, v in pretrained_state.items():
            if k in new_state and tuple(new_state[k].shape) == tuple(v.shape):
                matched[k] = v
                loaded_keys += 1
            else:
                skipped_keys += 1
        new_state.update(matched)
        custom.load_state_dict(new_state)
    head = custom.model[-1]
    info.update({
        "task": "pose",
        "custom_kpt_shape": list(getattr(custom, "kpt_shape", [])),
        "head_kpt_shape": list(getattr(head, "kpt_shape", [])),
        "nc": int(getattr(custom, "nc", nc)),
        "class_names_mode": dataset_mode,
        "head_type": type(head).__name__,
        "params": int(sum(p.numel() for p in custom.parameters())),
        "pretrained_layers_loaded": loaded_keys,
        "pretrained_layers_skipped_shape_mismatch": skipped_keys,
    })
    if info["custom_kpt_shape"] != EXPECTED_KPT_SHAPE or info["head_kpt_shape"] != EXPECTED_KPT_SHAPE:
        raise AssertionError(f"模型关键点形状未重建为 {EXPECTED_KPT_SHAPE}: {info}")
    # tiny structural forward check at 256x256 (head stride compatibility, 4 kpts)
    try:
        import torch
        custom.eval()
        with torch.no_grad():
            out = custom(torch.zeros(1, 3, 256, 256))
        if isinstance(out, dict):
            info["forward_check"] = "passed (dict output)"
        elif isinstance(out, (list, tuple)):
            info["forward_check"] = f"passed ({len(out)} outputs)"
        else:
            info["forward_check"] = f"passed ({type(out).__name__})"
    except Exception as e:
        info["messages"].append(f"forward check skipped/failed: {type(e).__name__}: {e}")
    return info


def run_dry_run(args: argparse.Namespace) -> int:
    missing = check_training_dependencies(require_ultralytics=True)
    if missing:
        return 2
    preset = EXP_PRESETS[args.exp]
    ds = validate_dataset_yaml(args.data)
    if preset["mode"] != ds["inferred_mode"]:
        raise AssertionError(
            f"exp={args.exp} 需要 mode={preset['mode']} 的数据集（names={stage1_names(preset['mode'])}），"
            f"但 {ds['yaml_path']} 推断为 mode={ds['inferred_mode']} (nc={ds['nc']})"
        )
    if SAFETY_AUG["flipud"] != 0.0 or abs(SAFETY_AUG["degrees"]) > SAFETY_DEGREES_LIMIT:
        raise AssertionError("安全增强锁被破坏")
    if abs(SAFETY_AUG["fliplr"] - 0.5) > 1e-9 or abs(SAFETY_AUG["hsv_h"] - 0.015) > 1e-9:
        raise AssertionError("安全增强锁被破坏")
    flip_check = check_flip_keypoint_mapping()
    model_info = inspect_model_structure(args.model, ds["nc"], preset["mode"])
    report = {
        "tool_version": TOOL_VERSION,
        "stage": "stage1",
        "dry_run": True,
        "exp": args.exp,
        "preset": preset,
        "train_input_kwargs": build_train_imgsz_kwargs(args.exp, preset),
        "dataset": ds,
        "safety_augmentation": dict(SAFETY_AUG),
        "safety_augmentation_locks_verified": True,
        "keypoint_flip_mapping_check": flip_check,
        "model_info": model_info,
        "passed": True,
    }
    out_path = args.dry_run_report
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[dry-run] OK exp={args.exp} imgsz={preset['imgsz']} mode={preset['mode']} "
        f"nc={ds['nc']} kpt_shape={ds['kpt_shape']} flip_idx={ds['flip_idx']} "
        f"labels={ds['label_files']} instances={ds['instances']} "
        f"model={model_info['requested_model']} pretrained={model_info['pretrained_loaded']} "
        f"head_kpt={model_info['head_kpt_shape']} params={model_info['params']}",
        flush=True,
    )
    if args.dry_run_report:
        print(f"[dry-run] report -> {out_path}", flush=True)
    return 0


def train_stage1(args: argparse.Namespace) -> int:
    missing = check_training_dependencies(require_ultralytics=True)
    if missing:
        return 2
    from ultralytics import YOLO

    preset = EXP_PRESETS[args.exp]
    ds = validate_dataset_yaml(args.data)
    if preset["mode"] != ds["inferred_mode"]:
        raise AssertionError(f"exp={args.exp} 需要 mode={preset['mode']}，但数据集为 {ds['inferred_mode']}")
    model = YOLO(str(args.model))
    project = Path(args.project).resolve()
    train_kwargs: Dict[str, Any] = {
        "data": ds["yaml_path"],
        "epochs": int(args.epochs),
        **build_train_imgsz_kwargs(args.exp, preset),
        "batch": int(args.batch),
        "project": str(project),
        "name": args.name or f"{args.exp}_{preset['mode']}",
        "exist_ok": True,
        "seed": int(args.seed),
        "workers": int(args.workers),
        "device": args.device,
        **SAFETY_AUG,
    }
    print(f"[train-stage1] exp={args.exp} preset={preset} data={ds['yaml_path']} safety={SAFETY_AUG}", flush=True)
    results = model.train(**train_kwargs)
    best = project / (args.name or f"{args.exp}_{preset['mode']}") / "weights" / "best.pt"
    summary = {
        "exp": args.exp, "preset": preset, "dataset": ds, "safety_augmentation": SAFETY_AUG,
        "train_kwargs": {k: v for k, v in train_kwargs.items() if k != "data"},
        "results_type": type(results).__name__, "best_checkpoint": str(best),
    }
    report_path = project / f"train_stage1_{args.exp}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    if args.export_onnx:
        from tools.export_stage1_onnx import export_stage1_onnx
        info = export_stage1_onnx(
            best if best.is_file() else args.model, Path(args.export_onnx), preset["imgsz"],
            batch=1, opset=args.opset,
        )
        summary["onnx_export"] = info
        report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"[train-stage1] ONNX -> {info}", flush=True)
    print(f"[train-stage1] done; report -> {report_path}", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 1 YOLO-Pose 训练封装（E0/E1/E2 预设 + 安全增强锁 + dry-run + ONNX 导出）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--exp", choices=["e0", "e1", "e2"], default="e2", help="实验预设：e0=640x640 joint, e1=896x672 joint, e2=896x672 stage1_agnostic")
    p.add_argument("--data", type=Path, required=True, help="导出数据集的 dataset.yaml（或其目录）")
    p.add_argument("--model", default="weights/yolo26n-pose.pt", help="预训练权重（支持 weights/yolo26n-pose.pt / yolo11n-pose.pt 切换）")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cpu", help="cpu / 0 / cuda:0 等")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--project", type=Path, default=Path("outputs/runs/stage1"))
    p.add_argument("--name", default=None)
    p.add_argument("--dry-run", action="store_true", help="仅校验数据集、模型结构、关键点索引与翻转映射后退出")
    p.add_argument("--dry-run-report", type=Path, default=None)
    p.add_argument("--export-onnx", type=Path, default=None, help="训练完成后导出静态 Shape ONNX 的路径")
    p.add_argument("--opset", type=int, default=12)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            return run_dry_run(args)
        return train_stage1(args)
    except AssertionError as e:
        print(f"\n[ASSERTION FAILED] {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
