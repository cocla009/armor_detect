# -*- coding: utf-8 -*-
"""Stage 2 extremely-lightweight decoupled multi-task Tiny-CNN + Stage2Loss.

Input : [B, 3, 48, 48] BGR ROI warped from the original full-resolution keyframe.
Output: 6 independent decoupled heads (NOT a single mutually-exclusive softmax):
    identity   : 9 classes (d1,d2,d3,d4,d5,d7,outpost,base,unknown)
    color      : 3 classes (red,blue,grey_off)
    validity   : 2 classes (background,armor)
    readability: 2 classes (unreadable,readable)
    display    : 4 classes (normal,off,flash,unknown)
    orientation: 4 classes (0deg,90deg,180deg,270deg)

Ops used are OpenVINO / TensorRT friendly:
Conv2d, BatchNorm2d, SiLU, AdaptiveAvgPool2d, Linear (plus static flatten/reshape).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from armor_vision.labels import (
    COLOR_NAMES,
    DISPLAY_NAMES,
    IDENTITY_NAMES,
    ORIENTATION_NAMES,
    READABILITY_NAMES,
    VALIDITY_NAMES,
)

HEAD_NAMES: Tuple[str, ...] = ("identity", "color", "validity", "readability", "display", "orientation")
HEAD_NUM_CLASSES: Dict[str, int] = {
    "identity": len(IDENTITY_NAMES),      # 9
    "color": len(COLOR_NAMES),            # 3
    "validity": len(VALIDITY_NAMES),      # 2
    "readability": len(READABILITY_NAMES),  # 2
    "display": len(DISPLAY_NAMES),        # 4
    "orientation": len(ORIENTATION_NAMES),  # 4
}
PARAM_COUNT_MIN = 50_000
PARAM_COUNT_MAX = 150_000


class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 Conv + BN + SiLU followed by pointwise 1x1 Conv + BN + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class Stage2Net(nn.Module):
    """Parameter count ~80K (strictly inside 50K-150K)."""

    def __init__(self, widths: Tuple[int, ...] = (16, 32, 64, 96, 128), neck_dim: int = 128) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),  # 48 -> 24
            nn.BatchNorm2d(c0),
            nn.SiLU(),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableConv(c0, c1, stride=2),  # 24 -> 12
            DepthwiseSeparableConv(c1, c1, stride=1),
            DepthwiseSeparableConv(c1, c2, stride=2),  # 12 -> 6
            DepthwiseSeparableConv(c2, c2, stride=1),
            DepthwiseSeparableConv(c2, c3, stride=2),  # 6 -> 3
            DepthwiseSeparableConv(c3, c3, stride=1),
            DepthwiseSeparableConv(c3, c4, stride=2),  # 3 -> 2
            DepthwiseSeparableConv(c4, c4, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.neck = nn.Sequential(
            nn.Linear(c4, neck_dim),
            nn.SiLU(),
        )
        self.heads = nn.ModuleDict({
            name: nn.Linear(neck_dim, num_cls) for name, num_cls in HEAD_NUM_CLASSES.items()
        })

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.stem(x)
        feat = self.features(feat)
        feat = self.pool(feat).flatten(1)
        emb = self.neck(feat)
        return {name: self.heads[name](emb) for name in HEAD_NAMES}


class Stage2ExportWrapper(nn.Module):
    """Wraps Stage2Net to emit a tuple of 6 logits tensors for clean static ONNX export."""

    def __init__(self, model: Stage2Net) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out = self.model(x)
        return tuple(out[name] for name in HEAD_NAMES)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return int(sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only)))


class Stage2Loss(nn.Module):
    """Multi-task loss with decoupled masks so background ROIs never pollute attribute heads.

    * ``validity``: computed on ALL samples (the only head trained on background negatives).
    * ``color`` / ``readability`` / ``display`` / ``orientation``: computed ONLY on samples
      with ``validity == armor (1)`` (negative ROIs, including vertical-flip mirror armor,
      must not force e.g. bright red/blue inverted plates toward ``grey_off``). When a batch
      has no armor samples the loss is a zero-valued tensor attached to the graph
      (``logits[name].sum() * 0.0``) with exact zero gradient.
    * ``identity``: masked to ``(validity == 1) & (readability == 1)`` with label-smoothed
      Focal CE (eps=0.05, gamma=1.5).
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        label_smoothing: float = 0.05,
        focal_gamma: float = 1.5,
    ) -> None:
        super().__init__()
        self.weights: Dict[str, float] = {
            "identity": 1.0,
            "color": 0.5,
            "validity": 1.0,
            "readability": 0.5,
            "display": 0.3,
            "orientation": 0.2,
        }
        if weights:
            self.weights.update({k: float(v) for k, v in weights.items()})
        self.label_smoothing = float(label_smoothing)
        self.focal_gamma = float(focal_gamma)
        self.last_mask_count: int = 0

    def focal_ce_label_smoothing(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample Focal CE (gamma) with label smoothing eps (soft targets)."""
        num_classes = logits.size(-1)
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        pt = p.gather(1, target.unsqueeze(1)).squeeze(1)
        logp_t = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        eps = self.label_smoothing
        if num_classes > 1 and eps > 0:
            logp_sum = logp.sum(dim=-1)
            ce_smooth = -((1.0 - eps) * logp_t + (eps / float(num_classes - 1)) * (logp_sum - logp_t))
        else:
            ce_smooth = -logp_t
        focal = torch.clamp(1.0 - pt, min=0.0, max=1.0).pow(self.focal_gamma) * ce_smooth
        return focal

    def forward(
        self,
        logits: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        device = logits["identity"].device
        losses: Dict[str, torch.Tensor] = {}
        # ---- identity: masked focal CE (label smoothing 0.05, gamma 1.5) ----
        validity_t = targets["validity"].long().to(device)
        readability_t = targets["readability"].long().to(device)
        identity_t = targets["identity"].long().to(device)
        mask = (validity_t == 1) & (readability_t == 1)
        self.last_mask_count = int(mask.sum().item())
        per_sample_id = self.focal_ce_label_smoothing(logits["identity"], identity_t)
        if bool(mask.any()):
            losses["identity"] = per_sample_id[mask].mean()
        else:
            # zero-valued loss still attached to the graph for stable backward
            losses["identity"] = logits["identity"].sum() * 0.0
        # ---- validity: trained on ALL samples (background vs armor) ----
        validity_logits = logits["validity"]
        losses["validity"] = F.cross_entropy(validity_logits, validity_t)
        # ---- attribute heads: strictly masked to armor positives only ----
        armor_mask = validity_t == 1
        has_armor = bool(armor_mask.any())
        for name in ("color", "readability", "display", "orientation"):
            tgt = targets[name].long().to(device)
            if has_armor:
                per_sample = F.cross_entropy(logits[name], tgt, reduction="none")
                losses[name] = per_sample[armor_mask].mean()
            else:
                # zero-valued loss attached to the graph: loss == 0 and grad == 0
                losses[name] = logits[name].sum() * 0.0
        total = logits["identity"].sum() * 0.0
        for name, w in self.weights.items():
            total = total + float(w) * losses[name]
        losses["total"] = total
        return losses


def export_stage2_onnx(
    model: Stage2Net,
    out_path: str | Path,
    batch_size: int = 8,
    opset: int = 13,
    verify_runtime: bool = True,
) -> Dict[str, Any]:
    """Export static-shape ONNX [batch_size, 3, 48, 48] and verify outputs."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    wrapper = Stage2ExportWrapper(model).eval()
    dummy = torch.zeros(int(batch_size), 3, 48, 48, dtype=torch.float32)
    export_kwargs: Dict[str, Any] = dict(
        input_names=["input"],
        output_names=list(HEAD_NAMES),
        opset_version=int(opset),
        do_constant_folding=True,
        dynamic_axes=None,
        dynamo=False,
    )
    with torch.no_grad():
        torch.onnx.export(wrapper, dummy, str(out_path), **export_kwargs)
    info: Dict[str, Any] = {
        "onnx_path": str(out_path),
        "batch_size": int(batch_size),
        "input_shape": [int(batch_size), 3, 48, 48],
        "output_names": list(HEAD_NAMES),
        "opset": int(opset),
        "params": count_parameters(model),
    }
    # ---- verify with torch forward ----
    with torch.no_grad():
        ref = model(dummy)
    info["torch_output_shapes"] = {k: [int(x) for x in v.shape] for k, v in ref.items()}
    # ---- verify with onnx if available (shape inference + optional onnxruntime) ----
    try:
        import onnx  # type: ignore
        onnx_model = onnx.load(str(out_path))
        onnx.checker.check_model(onnx_model)
        inferred = onnx.shape_inference.infer_shapes(onnx_model)
        out_shapes: Dict[str, List[int]] = {}
        for vi in inferred.graph.output:
            dims = []
            for d in vi.type.tensor_type.shape.dim:
                dims.append(int(d.dim_value) if d.HasField("dim_value") else -1)
            out_shapes[vi.name] = dims
        info["onnx_output_shapes"] = out_shapes
        expected_shapes = {name: [int(batch_size), HEAD_NUM_CLASSES[name]] for name in HEAD_NAMES}
        for name, exp in expected_shapes.items():
            got = out_shapes.get(name)
            if got != exp:
                raise RuntimeError(f"ONNX 输出形状不符: {name} expected={exp} got={got}")
        info["onnx_checker"] = "passed"
    except ImportError:
        info["onnx_checker"] = "onnx not installed (skipped)"
    if verify_runtime:
        try:
            import onnxruntime as ort  # type: ignore
            sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            feeds = {inp_name: dummy.numpy().astype("float32")}
            outs = sess.run(None, feeds)
            names = [o.name for o in sess.get_outputs()]
            rt_shapes = {n: [int(x) for x in arr.shape] for n, arr in zip(names, outs)}
            info["onnxruntime_output_shapes"] = rt_shapes
            for name in HEAD_NAMES:
                if rt_shapes.get(name) != [int(batch_size), HEAD_NUM_CLASSES[name]]:
                    raise RuntimeError(f"onnxruntime 输出形状不符: {name} -> {rt_shapes.get(name)}")
            info["onnxruntime_check"] = "passed"
        except ImportError:
            info["onnxruntime_check"] = "onnxruntime not installed (skipped)"
    return info
