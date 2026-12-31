#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Static-shape ONNX export helper for Stage 1 YOLO-Pose (4 keypoints).

Verified static input shape: [batch, 3, height, width] (e0: [1,3,640,640];
e1/e2: [1,3,672,896] for exact 4:3 896x672 input with zero letterbox on 4:3 frames).

If a raw pretrained .pt with 17 COCO keypoints is given, a 4-keypoint structural model
is rebuilt from its YAML config (weights are NOT the trained model; intended for
pipeline/ONNX-shape verification). Pass a Stage-1 trained checkpoint for deployment.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from armor_vision.labels import KPT_SHAPE, stage1_names  # noqa: E402
from tools.train_stage1 import EXP_PRESETS, check_training_dependencies  # noqa: E402


def export_stage1_onnx(
    model_source: str | Path,
    out_path: str | Path,
    imgsz_wh: Sequence[int] = (896, 672),
    batch: int = 1,
    opset: int = 12,
    nc: Optional[int] = None,
    source_kpt_shape: Sequence[int] = KPT_SHAPE,
) -> Dict[str, Any]:
    missing = check_training_dependencies(require_ultralytics=True)
    if missing:
        raise RuntimeError("缺少训练/导出依赖: " + ", ".join(missing))
    from ultralytics import YOLO
    import onnx  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src = Path(model_source)
    notes: List[str] = []
    yolo = YOLO(str(model_source))
    if getattr(yolo, "task", None) != "pose":
        raise ValueError(f"Stage 1 导出要求 pose 模型，实际 task={yolo.task}")
    head = yolo.model.model[-1]
    kpt = list(getattr(head, "kpt_shape", getattr(yolo.model, "kpt_shape", [])))
    if kpt[:2] != list(source_kpt_shape):
        if src.suffix.lower() == ".yaml":
            raise ValueError(f"提供的 yaml 模型 kpt_shape={kpt} != {list(source_kpt_shape)}")
        # Rebuild a 4-keypoint structural model from the pretrained YAML config
        cfg = copy.deepcopy(yolo.model.yaml)
        cfg["kpt_shape"] = list(source_kpt_shape)
        cfg["nc"] = int(nc if nc is not None else getattr(head, "nc", 3))
        cfg["yaml_file"] = None
        tmp_dir = out_path.parent / ".stage1_onnx_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_yaml = tmp_dir / f"{src.stem}_4kpt.yaml"
        tmp_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        yolo = YOLO(str(tmp_yaml))
        notes.append(
            f"source model kpt_shape={kpt} 与目标 {list(source_kpt_shape)} 不同："
            "已按 yaml 重建 4 关键点结构模型（未加载原 17 关键点权重，仅用于结构/ONNX 形状验证）"
        )
    h, w = int(imgsz_wh[1]), int(imgsz_wh[0])
    exported = yolo.export(
        format="onnx",
        imgsz=[h, w],  # Ultralytics export expects [height, width]
        batch=int(batch),
        dynamic=False,
        opset=int(opset),
        simplify=False,
        device="cpu",
    )
    exported_path = Path(str(exported))
    if exported_path.resolve() != out_path.resolve():
        shutil.move(str(exported_path), str(out_path))
    model_onnx = onnx.load(str(out_path))
    onnx.checker.check_model(model_onnx)
    inp = model_onnx.graph.input[0]
    dims = [int(d.dim_value) if d.HasField("dim_value") else -1 for d in inp.type.tensor_type.shape.dim]
    expected_in = [int(batch), 3, h, w]
    if dims != expected_in:
        raise AssertionError(f"ONNX 静态输入形状不符: expected={expected_in} got={dims}")
    meta = {}
    try:
        for prop in model_onnx.metadata_props:
            meta[prop.key] = prop.value
    except Exception:
        pass
    kpt_meta = meta.get("kpt_shape")
    if kpt_meta:
        try:
            parsed = yaml.safe_load(kpt_meta) if isinstance(kpt_meta, str) else kpt_meta
            if list(parsed[:2]) != list(source_kpt_shape):
                raise AssertionError(f"ONNX metadata kpt_shape={parsed} != {list(source_kpt_shape)}")
        except AssertionError:
            raise
        except Exception:
            pass
    out_shapes = {}
    for vi in model_onnx.graph.output:
        odims = [int(d.dim_value) if d.HasField("dim_value") else -1 for d in vi.type.tensor_type.shape.dim]
        out_shapes[vi.name] = odims
    info = {
        "onnx_path": str(out_path.resolve()),
        "input_name": inp.name,
        "input_shape_nchw": dims,
        "torch_imgsz_wh": [w, h],
        "batch": int(batch),
        "opset": int(opset),
        "outputs": out_shapes,
        "kpt_shape_metadata": kpt_meta,
        "notes": notes,
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
    }
    return info


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 1 YOLO-Pose 静态 Shape ONNX 导出",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--exp", choices=["e0", "e1", "e2"], default="e2")
    p.add_argument("--model", required=True, help="训练后权重 .pt 或模型 yaml（需 4 关键点）")
    p.add_argument("--out", type=Path, required=True, help="输出 .onnx 路径")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--opset", type=int, default=12)
    p.add_argument("--nc", type=int, default=None)
    p.add_argument("--report", type=Path, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        preset = EXP_PRESETS[args.exp]
        nc = args.nc if args.nc is not None else len(stage1_names(preset["mode"]))
        info = export_stage1_onnx(
            args.model, args.out, imgsz_wh=preset["imgsz"], batch=args.batch,
            opset=args.opset, nc=nc,
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[onnx-stage1] exp={args.exp} -> {info['onnx_path']} input={info['input_shape_nchw']} "
              f"size={info['size_mb']}MB", flush=True)
        return 0
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
