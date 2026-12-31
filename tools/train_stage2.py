#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2 Tiny-CNN training / validation / static-batch ONNX export.

Features:
  - Reads ``stage2_manifest.jsonl`` (48x48 ROI PNGs + decoupled multi-task labels).
  - Full PyTorch train/val loop: AdamW + cosine annealing, best-checkpoint saving.
  - Per-epoch metrics: identity Macro-F1 (on readable armor only), color accuracy,
    validity AUROC, background false-positive rate (plus readability diagnostics).
  - After training: exports static-batch ONNX (default [8, 3, 48, 48]) and verifies
    output shapes & parameter count with onnx/onnxruntime (fallback: PyTorch forward).

Usage:
    .venv/bin/python tools/train_stage2.py \
        --manifest datasets/stage2_manifest.jsonl --out-dir runs/stage2 \
        --epochs 10 --batch-size 64 --onnx-batch-size 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except Exception as e:  # pragma: no cover
    print(
        "[deps] 缺少 PyTorch。请安装:\n"
        "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu\n"
        "  pip install onnx onnxruntime pyyaml\n"
        "  (完整清单见 requirements_train.txt)",
        file=sys.stderr,
    )
    raise

import cv2  # noqa: E402

from armor_vision.augment.optical_aug import augment_stage2_roi  # noqa: E402
from armor_vision.labels import (  # noqa: E402
    COLOR_NAMES,
    DISPLAY_NAMES,
    IDENTITY_NAMES,
    ORIENTATION_NAMES,
    READABILITY_NAMES,
    VALIDITY_NAMES,
)
from armor_vision.models.stage2_net import (  # noqa: E402
    HEAD_NAMES,
    HEAD_NUM_CLASSES,
    PARAM_COUNT_MAX,
    PARAM_COUNT_MIN,
    Stage2Loss,
    Stage2Net,
    count_parameters,
    export_stage2_onnx,
)

TOOL_VERSION = "0.3.0"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_stage2_manifest(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"stage2_manifest.jsonl 不存在: {path}")
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception as e:
                raise RuntimeError(f"{path} 第 {line_no} 行解析失败: {e}") from e
    if not rows:
        raise RuntimeError(f"stage2_manifest.jsonl 为空: {path}")
    return rows


class Stage2ROIDataset(Dataset):
    """In-memory 48x48 ROI dataset (few thousand tiny PNGs fit easily in RAM)."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        root_dir: Path,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.root_dir = Path(root_dir)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = 0
        self.images: List[np.ndarray] = []
        for r in records:
            p = self.root_dir / r["image_path"]
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None or img.shape != (48, 48, 3):
                raise RuntimeError(f"Stage2 ROI 读取失败或形状非 48x48x3: {p} shape={None if img is None else img.shape}")
            self.images.append(img)
        self.labels: Dict[str, torch.Tensor] = {
            name: torch.tensor([int(r[name]) for r in records], dtype=torch.long)
            for name in HEAD_NAMES
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img = self.images[idx]
        if self.augment:
            img = augment_stage2_roi(
                img, seed=self.seed + self.epoch * 100003 + idx * 17, hsv_h=0.015
            )
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        x = (x - 0.5) / 0.5
        y = {name: self.labels[name][idx] for name in HEAD_NAMES}
        return x, y


# ---------------------------------------------------------------------------
# Metrics (numpy only, no sklearn dependency)
# ---------------------------------------------------------------------------

def macro_f1_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.size == 0:
        return 0.0
    present = sorted(set(int(x) for x in yt.tolist()))
    f1s: List[float] = []
    for c in present:
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def binary_auroc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    pos = yt == 1
    neg = yt == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(sc, kind="mergesort")
    sorted_scores = sc[order]
    ranks = np.empty(len(sc), dtype=np.float64)
    i = 0
    while i < len(sc):
        j = i
        while j + 1 < len(sc) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)  # 1-based average rank for ties
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = float(ranks[pos].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def compute_metrics_from_logits(
    logits_list: List[Dict[str, np.ndarray]],
    labels_list: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    if not logits_list:
        return {}
    cat = {name: np.concatenate([lg[name] for lg in logits_list], axis=0) for name in HEAD_NAMES}
    y = {name: np.asarray(labels_list[name], dtype=np.int64) for name in HEAD_NAMES}
    pred = {name: np.argmax(cat[name], axis=1) for name in HEAD_NAMES}
    # identity macro-F1: masked to validity==armor AND readability==readable
    mask_readable_armor = (y["validity"] == 1) & (y["readability"] == 1)
    id_macro_f1 = macro_f1_score(y["identity"][mask_readable_armor], pred["identity"][mask_readable_armor])
    id_acc_all = float(np.mean(pred["identity"] == y["identity"])) if len(y["identity"]) else 0.0
    # color accuracy on armor samples (GT validity == armor)
    armor_mask = y["validity"] == 1
    color_acc = (
        float(np.mean(pred["color"][armor_mask] == y["color"][armor_mask])) if bool(armor_mask.any()) else 0.0
    )
    # validity AUROC using P(armor) = softmax(logits)[:,1]
    val_logits = cat["validity"]
    exp_val = np.exp(val_logits - val_logits.max(axis=1, keepdims=True))
    probs_armor = exp_val[:, 1] / np.maximum(exp_val.sum(axis=1), 1e-12)
    auroc = binary_auroc(y["validity"], probs_armor)
    bg_mask = y["validity"] == 0
    background_fp_rate = (
        float(np.mean(pred["validity"][bg_mask] == 1)) if bool(bg_mask.any()) else 0.0
    )
    # readability diagnostics
    unreadable_mask = y["readability"] == 0
    rejection_cov = (
        float(np.mean(pred["readability"][unreadable_mask] == 0)) if bool(unreadable_mask.any()) else 0.0
    )
    accepted_mask = (y["readability"] == 1) & (pred["readability"] == 1) & armor_mask
    accepted_acc = (
        float(np.mean(pred["identity"][accepted_mask] == y["identity"][accepted_mask]))
        if bool(accepted_mask.any()) else 0.0
    )
    return {
        "samples": int(len(y["identity"])),
        "identity_macro_f1": round(float(id_macro_f1), 4),
        "identity_macro_f1_mask_count": int(mask_readable_armor.sum()),
        "identity_acc_all": round(float(id_acc_all), 4),
        "color_acc": round(float(color_acc), 4),
        "validity_auroc": round(float(auroc), 4) if auroc is not None else None,
        "background_fp_rate": round(float(background_fp_rate), 4),
        "readability_rejection_coverage": round(float(rejection_cov), 4),
        "readability_accepted_accuracy": round(float(accepted_acc), 4),
    }


# ---------------------------------------------------------------------------
# Train / validation loops
# ---------------------------------------------------------------------------

def evaluate(
    model: Stage2Net,
    loader: DataLoader,
    device: torch.device,
    criterion: Stage2Loss,
    max_batches: int = 0,
) -> Tuple[float, Dict[str, Any]]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    logits_list: List[Dict[str, np.ndarray]] = []
    label_lists: Dict[str, List[np.ndarray]] = {name: [] for name in HEAD_NAMES}
    with torch.no_grad():
        for step, (x, labels) in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            labels_dev = {k: v.to(device, non_blocking=True) for k, v in labels.items()}
            logits = model(x)
            losses = criterion(logits, labels_dev)
            total_loss += float(losses["total"].detach().cpu().item())
            n_batches += 1
            logits_list.append({k: logits[k].detach().cpu().numpy() for k in HEAD_NAMES})
            for name in HEAD_NAMES:
                label_lists[name].append(labels[name].numpy())
    avg_loss = total_loss / max(1, n_batches)
    if logits_list:
        metrics = compute_metrics_from_logits(logits_list, {k: np.concatenate(v, axis=0) for k, v in label_lists.items()})
    else:
        metrics = {}
    return avg_loss, metrics


def save_checkpoint(path: Path, model: Stage2Net, epoch: int, val_metrics: Dict[str, Any],
                    selection_score: float, config: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "tool_version": TOOL_VERSION,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "val_metrics": val_metrics,
        "selection_score": float(selection_score),
        "config": config,
        "head_num_classes": dict(HEAD_NUM_CLASSES),
        "identity_names": list(IDENTITY_NAMES),
        "color_names": list(COLOR_NAMES),
        "validity_names": list(VALIDITY_NAMES),
        "readability_names": list(READABILITY_NAMES),
        "display_names": list(DISPLAY_NAMES),
        "orientation_names": list(ORIENTATION_NAMES),
        "params": count_parameters(model),
    }
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(ckpt, str(tmp))
    os.replace(tmp, path)


def selection_score_of(metrics: Dict[str, Any]) -> float:
    """Composite validation score: high identity F1 / color acc / AUROC, low background FP."""
    idf1 = float(metrics.get("identity_macro_f1", 0.0) or 0.0)
    col = float(metrics.get("color_acc", 0.0) or 0.0)
    auc = float(metrics.get("validity_auroc", 0.5) if metrics.get("validity_auroc") is not None else 0.5)
    bfp = float(metrics.get("background_fp_rate", 0.0) or 0.0)
    return idf1 + col + auc - bfp


def train(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_stage2_manifest(manifest_path)
    root_dir = manifest_path.parent
    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in records:
        s = str(r.get("split"))
        if s in by_split:
            by_split[s].append(r)
    if not by_split["train"]:
        raise RuntimeError("stage2_manifest 中没有 split=train 样本")
    if not by_split["val"]:
        raise RuntimeError("stage2_manifest 中没有 split=val 样本")
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_str = str(args.device)
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    train_ds = Stage2ROIDataset(by_split["train"], root_dir, augment=bool(args.augment), seed=seed)
    val_ds = Stage2ROIDataset(by_split["val"], root_dir, augment=False, seed=seed)
    test_ds = Stage2ROIDataset(by_split["test"], root_dir, augment=False, seed=seed) if by_split["test"] else None

    def _loader(ds: Stage2ROIDataset, shuffle: bool, bs: int) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(ds, batch_size=min(int(bs), max(1, len(ds))), shuffle=shuffle,
                          num_workers=0, drop_last=False, generator=g if shuffle else None)

    train_loader = _loader(train_ds, True, args.batch_size)
    val_loader = _loader(val_ds, False, args.batch_size)
    test_loader = _loader(test_ds, False, args.batch_size) if test_ds is not None else None

    model = Stage2Net()
    n_params = count_parameters(model)
    if not (PARAM_COUNT_MIN <= n_params <= PARAM_COUNT_MAX):
        raise AssertionError(f"Stage2Net 参数量 {n_params} 不在 [{PARAM_COUNT_MIN}, {PARAM_COUNT_MAX}]")
    model.to(device)
    criterion = Stage2Loss(label_smoothing=0.05, focal_gamma=1.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)), eta_min=float(args.lr) * 0.01)

    ckpt_dir = out_dir / "checkpoints"
    best_path = ckpt_dir / "best_stage2.pt"
    last_path = ckpt_dir / "last_stage2.pt"
    best_score = -math.inf
    best_epoch = 0
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    config = {
        "manifest": str(manifest_path), "epochs": int(args.epochs), "batch_size": int(args.batch_size),
        "lr": float(args.lr), "weight_decay": float(args.weight_decay), "seed": seed,
        "device": device_str, "augment": bool(args.augment), "onnx_batch_size": int(args.onnx_batch_size),
        "max_batches": int(args.max_batches), "max_val_batches": int(args.max_val_batches),
    }
    split_counts = {s: len(by_split[s]) for s in ("train", "val", "test")}
    print(
        f"[stage2] samples={split_counts} params={n_params} device={device} "
        f"epochs={args.epochs} batch={args.batch_size} augment={bool(args.augment)}",
        flush=True,
    )
    t0 = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        train_ds.set_epoch(epoch)
        model.train()
        running = 0.0
        running_parts: Dict[str, float] = {k: 0.0 for k in ("total",) + HEAD_NAMES}
        n_train_batches = 0
        for step, (x, labels) in enumerate(train_loader):
            if args.max_batches and step >= int(args.max_batches):
                break
            x = x.to(device, non_blocking=True)
            labels_dev = {k: v.to(device, non_blocking=True) for k, v in labels.items()}
            logits = model(x)
            losses = criterion(logits, labels_dev)
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            lt = float(losses["total"].detach().cpu().item())
            running += lt
            n_train_batches += 1
            for k in running_parts:
                if k in losses:
                    running_parts[k] += float(losses[k].detach().cpu().item())
        scheduler.step()
        train_loss = running / max(1, n_train_batches)
        val_loss, val_metrics = evaluate(model, val_loader, device, criterion, max_batches=int(args.max_val_batches))
        score = selection_score_of(val_metrics)
        entry = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "selection_score": round(score, 5),
            "val_metrics": val_metrics,
        }
        history.append(entry)
        is_best = score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            best_metrics = dict(val_metrics)
            save_checkpoint(best_path, model, epoch, val_metrics, score, config)
        save_checkpoint(last_path, model, epoch, val_metrics, score, config)
        print(
            f"[stage2 epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"identity_macro_f1={val_metrics.get('identity_macro_f1')} color_acc={val_metrics.get('color_acc')} "
            f"validity_auroc={val_metrics.get('validity_auroc')} "
            f"background_fp_rate={val_metrics.get('background_fp_rate')} best={is_best}",
            flush=True,
        )

    # reload best checkpoint
    best_ckpt = torch.load(str(best_path), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device).eval()
    test_metrics: Optional[Dict[str, Any]] = None
    if test_loader is not None:
        _, test_metrics = evaluate(model, test_loader, device, criterion, max_batches=0)

    # static-batch ONNX export + verification
    onnx_path = out_dir / f"stage2_static_batch{int(args.onnx_batch_size)}.onnx"
    onnx_info = export_stage2_onnx(
        model.cpu(), onnx_path, batch_size=int(args.onnx_batch_size), opset=int(args.opset), verify_runtime=True
    )
    report = {
        "tool_version": TOOL_VERSION,
        "stage": "stage2",
        "manifest": str(manifest_path),
        "out_dir": str(out_dir),
        "split_counts": split_counts,
        "validity_counts": {
            s: {name: int(sum(1 for r in by_split[s] if int(r["validity"]) == i)) for i, name in enumerate(VALIDITY_NAMES)}
            for s in ("train", "val", "test")
        },
        "sample_kind_counts": {
            s: {k: int(v) for k, v in _counter(r["sample_kind"] for r in by_split[s]).items()}
            for s in ("train", "val", "test")
        },
        "params": n_params,
        "param_range_ok": bool(PARAM_COUNT_MIN <= n_params <= PARAM_COUNT_MAX),
        "config": config,
        "history": history,
        "best_epoch": int(best_epoch),
        "best_val_metrics": best_metrics,
        "best_selection_score": round(float(best_score), 5),
        "test_metrics": test_metrics,
        "checkpoints": {"best": str(best_path), "last": str(last_path)},
        "onnx_export": onnx_info,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    report_path = out_dir / "train_stage2_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage2] done best_epoch={best_epoch} val={best_metrics} test={test_metrics}; "
        f"params={n_params} onnx={onnx_info['onnx_path']} shapes={onnx_info.get('onnx_output_shapes')} "
        f"report={report_path}",
        flush=True,
    )
    return 0


def _counter(it: Any) -> Dict[str, int]:
    from collections import Counter
    c = Counter(it)
    return {str(k): int(v) for k, v in sorted(c.items())}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 2 Tiny-CNN 训练 / 验证 / 静态 Batch ONNX 导出",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest", type=Path, default=Path("outputs/datasets/stage2_manifest.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/runs/stage2"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0")
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                   help="启用 Stage2 安全光学增强（无翻转/无 90° 旋转，Hue 抖动 <= ±0.02）")
    p.add_argument("--max-batches", type=int, default=0, help="每轮最多训练 batch 数（0=全部，调试用）")
    p.add_argument("--max-val-batches", type=int, default=0, help="每轮最多验证 batch 数（0=全部）")
    p.add_argument("--onnx-batch-size", type=int, default=8, help="静态 ONNX 导出 batch（推荐 8 或 12）")
    p.add_argument("--opset", type=int, default=13)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.onnx_batch_size <= 0:
            raise ValueError("--onnx-batch-size 必须 > 0")
        if args.epochs <= 0:
            raise ValueError("--epochs 必须 > 0")
        return train(args)
    except AssertionError as e:
        print(f"\n[ASSERTION FAILED] {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
