#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 + Stage 2 一键端到端推理、可视化（图片/目录/视频）与定量评测脚本。

支持两种核心用法：
1. 定量评测 test 集（自动生成 pred.json → 调用 eval_pipeline.py 出成绩单 + 4x4 对比拼图）：
   .venv/bin/python tools/infer_and_eval.py \
       --stage1 runs/stage1/e2_stage1_agnostic/weights/best.pt \
       --stage2 runs/stage2/checkpoints/best_stage2.pt \
       --eval-gt datasets/stage1_stage1_agnostic_video_holdout/instance_meta.json \
       --gt-samples datasets/stage2_manifest.jsonl \
       --keyframes-dir keyframes \
       --split test \
       --out-dir runs/eval_e2

2. 可视化看图 / 看视频（输入单张图片、图片目录或 .mp4 视频，画出 P0-P3 四点 + 颜色 + 数字 + FPS）：
   .venv/bin/python tools/infer_and_eval.py \
       --stage1 runs/stage1/e2_stage1_agnostic/weights/best.pt \
       --stage2 runs/stage2/checkpoints/best_stage2.pt \
       --source data/焦距24mm、距离≈3m、相机高度≈60cm平视/红方/3号/1.mp4 \
       --out-dir runs/vis_demo --max-frames 300 --stride 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from armor_vision.data.export_datasets import warp_quad_to_roi
from armor_vision.labels import (
    COLOR_NAMES,
    DISPLAY_NAMES,
    IDENTITY_NAMES,
    ORIENTATION_NAMES,
    READABILITY_NAMES,
    STAGE1_AGNOSTIC_NAMES,
    STAGE1_JOINT_NAMES,
    VALIDITY_NAMES,
    parse_stage1_label,
)
from armor_vision.models.stage2_net import HEAD_NAMES, Stage2Net
from tools.eval_pipeline import (
    evaluate_predictions,
    load_gt_frames,
    load_samples,
    render_report_md,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Runners
# ---------------------------------------------------------------------------

class Stage1Runner:
    """Ultralytics YOLO-Pose Stage 1 推理封装（支持 .pt 或 Ultralytics 兼容 .onnx）。"""

    def __init__(
        self,
        model_path: Path,
        imgsz: int = 896,
        conf: float = 0.25,
        iou: float = 0.55,
        device: str = "auto",
        mode: str = "auto",
    ) -> None:
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Stage 1 模型不存在: {self.model_path}")
        self.model = YOLO(str(self.model_path), task="pose")
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        if device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)
        names_raw = getattr(self.model, "names", None) or {}
        if isinstance(names_raw, dict):
            self.names = [str(names_raw[k]) for k in sorted(names_raw.keys())]
        else:
            self.names = [str(x) for x in names_raw]
        if mode == "auto":
            if self.names == STAGE1_JOINT_NAMES:
                self.mode = "joint"
            else:
                self.mode = "stage1_agnostic"
        else:
            self.mode = mode

    def predict(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        results = self.model.predict(
            source=img_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            return []
        boxes_cls = r.boxes.cls.detach().cpu().numpy().astype(int)
        boxes_conf = r.boxes.conf.detach().cpu().numpy().astype(float)
        kpts_xy = r.keypoints.xy.detach().cpu().numpy().astype(np.float64)  # [N, 4, 2]
        out: List[Dict[str, Any]] = []
        for i in range(len(boxes_cls)):
            if kpts_xy.shape[1] < 4:
                continue
            quad = kpts_xy[i, :4, :2]
            cid = int(boxes_cls[i])
            cname = self.names[cid] if 0 <= cid < len(self.names) else "grey_off"
            if self.mode == "joint":
                try:
                    color_name, identity_name = parse_stage1_label(cname)
                except Exception:
                    color_name, identity_name = "grey_off", "unknown"
            else:
                color_name = cname if cname in COLOR_NAMES else "grey_off"
                identity_name = "unknown"
            out.append({
                "quad_px": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in quad],
                "score": round(float(boxes_conf[i]), 5),
                "color": color_name,
                "identity": identity_name,
                "validity": "armor",
                "readability": "readable",
                "display": "normal",
                "orientation": "0deg",
            })
        out.sort(key=lambda x: -float(x["score"]))
        return out


class Stage2Runner:
    """Stage 2 48x48 多任务 Tiny-CNN 推理封装（同时支持 .pt 权重与静态 Batch .onnx）。"""

    def __init__(self, model_path: Path, device: str = "auto", roi_margin: float = 0.13) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Stage 2 模型不存在: {self.model_path}")
        self.roi_margin = float(roi_margin)
        self.is_onnx = self.model_path.suffix.lower() == ".onnx"
        if self.is_onnx:
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (
                device != "cpu" and torch.cuda.is_available()
            ) else ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(str(self.model_path), providers=providers)
            inp = self.sess.get_inputs()[0]
            self.inp_name = inp.name
            self.static_batch = int(inp.shape[0]) if isinstance(inp.shape[0], int) and inp.shape[0] > 0 else 8
            self.out_names = [o.name for o in self.sess.get_outputs()]
            self.model = None
            self.device = torch.device("cpu")
        else:
            dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
            self.device = torch.device(dev_str)
            ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.model = Stage2Net()
            self.model.load_state_dict(state)
            self.model.to(self.device).eval()
            self.sess = None
            self.static_batch = 64

    @staticmethod
    def _preprocess_rois(rois: Sequence[np.ndarray]) -> np.ndarray:
        batch = np.stack(rois, axis=0).astype(np.float32)  # [N, 48, 48, 3] BGR
        batch = np.transpose(batch, (0, 3, 1, 2)) / 255.0
        batch = (batch - 0.5) / 0.5
        return np.ascontiguousarray(batch, dtype=np.float32)

    @staticmethod
    def _softmax_np(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)

    def predict_rois(self, rois: Sequence[np.ndarray]) -> List[Dict[str, Any]]:
        if not rois:
            return []
        x_all = self._preprocess_rois(rois)
        n = x_all.shape[0]
        logits_cat: Dict[str, List[np.ndarray]] = {h: [] for h in HEAD_NAMES}

        if self.is_onnx:
            assert self.sess is not None
            bs = self.static_batch
            for start in range(0, n, bs):
                chunk = x_all[start:start + bs]
                cur = chunk.shape[0]
                if cur < bs:
                    pad = np.zeros((bs - cur, 3, 48, 48), dtype=np.float32)
                    chunk = np.concatenate([chunk, pad], axis=0)
                outs = self.sess.run(None, {self.inp_name: chunk})
                for name, arr in zip(self.out_names, outs):
                    if name in logits_cat:
                        logits_cat[name].append(arr[:cur])
        else:
            assert self.model is not None
            with torch.no_grad():
                for start in range(0, n, self.static_batch):
                    xt = torch.from_numpy(x_all[start:start + self.static_batch]).to(self.device)
                    out = self.model(xt)
                    for name in HEAD_NAMES:
                        logits_cat[name].append(out[name].detach().cpu().numpy())

        merged = {h: np.concatenate(logits_cat[h], axis=0) for h in HEAD_NAMES}
        probs = {h: self._softmax_np(merged[h]) for h in HEAD_NAMES}
        preds: List[Dict[str, Any]] = []
        for i in range(n):
            id_idx = int(np.argmax(probs["identity"][i]))
            col_idx = int(np.argmax(probs["color"][i]))
            val_idx = int(np.argmax(probs["validity"][i]))
            read_idx = int(np.argmax(probs["readability"][i]))
            disp_idx = int(np.argmax(probs["display"][i]))
            ori_idx = int(np.argmax(probs["orientation"][i]))
            preds.append({
                "identity": IDENTITY_NAMES[id_idx],
                "identity_conf": round(float(probs["identity"][i, id_idx]), 4),
                "color": COLOR_NAMES[col_idx],
                "color_conf": round(float(probs["color"][i, col_idx]), 4),
                "validity": VALIDITY_NAMES[val_idx],
                "validity_prob_armor": round(float(probs["validity"][i, 1]), 4),
                "readability": READABILITY_NAMES[read_idx],
                "readability_prob": round(float(probs["readability"][i, 1]), 4),
                "display": DISPLAY_NAMES[disp_idx],
                "orientation": ORIENTATION_NAMES[ori_idx],
            })
        return preds

    def refine_detections(
        self,
        img_bgr: np.ndarray,
        dets: List[Dict[str, Any]],
        filter_bg: bool = True,
        k_max: int = 12,
    ) -> List[Dict[str, Any]]:
        if not dets:
            return []
        cands = dets[:k_max]
        rois = [
            warp_quad_to_roi(img_bgr, np.asarray(d["quad_px"], dtype=np.float64), margin=self.roi_margin, out_size=48)
            for d in cands
        ]
        s2_preds = self.predict_rois(rois)
        out: List[Dict[str, Any]] = []
        for d, s2 in zip(cands, s2_preds):
            merged = dict(d)
            merged.update(s2)
            if filter_bg and merged["validity"] != "armor":
                continue
            out.append(merged)
        return out


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def draw_detections(
    img_bgr: np.ndarray,
    preds: Sequence[Dict[str, Any]],
    gts: Optional[Sequence[Dict[str, Any]]] = None,
    header_text: Optional[str] = None,
) -> np.ndarray:
    vis = img_bgr.copy()
    H, W = vis.shape[:2]
    scale = max(0.55, min(1.4, W / 1600.0))
    thick = max(2, int(round(2.2 * scale)))

    if gts:
        for g in gts:
            gq = np.asarray(g["quad_px"], dtype=np.int32).reshape(4, 2)
            cv2.polylines(vis, [gq], True, (0, 220, 0), max(1, thick - 1), cv2.LINE_AA)

    for d in preds:
        q = np.asarray(d["quad_px"], dtype=np.float64).reshape(4, 2)
        qi = np.rint(q).astype(np.int32)
        col_name = str(d.get("color", "grey_off"))
        poly_color = (60, 80, 255) if col_name == "red" else (255, 160, 40) if col_name == "blue" else (180, 180, 180)
        cv2.polylines(vis, [qi], True, poly_color, thick, cv2.LINE_AA)
        for k, (px, py) in enumerate(qi):
            cv2.circle(vis, (int(px), int(py)), max(3, thick + 1), (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                vis, f"P{k}", (int(px) + 4, int(py) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (0, 255, 255), max(1, thick - 1), cv2.LINE_AA,
            )
        ident = str(d.get("identity", "unknown"))
        read = str(d.get("readability", "readable"))
        score = float(d.get("score", 0.0))
        tag = f"{col_name}:{ident} {score:.2f}"
        if read != "readable":
            tag += " [UNREAD]"
        tx = int(np.clip(q[:, 0].min(), 4, max(4, W - 260)))
        ty = int(np.clip(q[:, 1].min() - 10, 24, H - 10))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62 * scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62 * scale, (255, 255, 255), max(1, thick), cv2.LINE_AA)

    if header_text:
        cv2.rectangle(vis, (0, 0), (W, int(36 * scale)), (20, 20, 20), -1)
        cv2.putText(
            vis, header_text, (10, int(25 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65 * scale, (0, 255, 200), max(1, thick), cv2.LINE_AA,
        )
    return vis


def make_grid(tiles: Sequence[np.ndarray], cols: int = 4, rows: int = 4, tile_wh: Tuple[int, int] = (480, 270)) -> np.ndarray:
    tw, th = tile_wh
    out_tiles: List[np.ndarray] = []
    for im in list(tiles)[: cols * rows]:
        out_tiles.append(cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA))
    while len(out_tiles) < cols * rows:
        out_tiles.append(np.full((th, tw, 3), 24, dtype=np.uint8))
    grid_rows = [np.hstack(out_tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    return np.vstack(grid_rows)


def iter_video_frames(video_path: Path, stride: int = 1, max_frames: int = 300) -> Tuple[float, Tuple[int, int], Iterator[Tuple[int, np.ndarray]]]:
    """优先用 PyAV 读取视频（支持 4K HEVC），回退 cv2.VideoCapture。"""
    try:
        import av  # type: ignore

        c = av.open(str(video_path))
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 30.0
        w, h = int(s.codec_context.width), int(s.codec_context.height)
        c.close()

        def _gen_av() -> Iterator[Tuple[int, np.ndarray]]:
            cont = av.open(str(video_path))
            try:
                stream = cont.streams.video[0]
                stream.codec_context.thread_type = "AUTO"
                yielded = 0
                for idx, frame in enumerate(cont.decode(stream)):
                    if idx % max(1, stride) != 0:
                        continue
                    bgr = frame.to_ndarray(format="bgr24")
                    yield idx, bgr
                    yielded += 1
                    if max_frames > 0 and yielded >= max_frames:
                        break
            finally:
                cont.close()

        return fps, (w, h), _gen_av()
    except Exception:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        def _gen_cv2() -> Iterator[Tuple[int, np.ndarray]]:
            cap2 = cv2.VideoCapture(str(video_path))
            try:
                idx = 0
                yielded = 0
                while True:
                    ok, frame = cap2.read()
                    if not ok or frame is None:
                        break
                    if idx % max(1, stride) == 0:
                        yield idx, frame
                        yielded += 1
                        if max_frames > 0 and yielded >= max_frames:
                            break
                    idx += 1
            finally:
                cap2.release()

        return fps, (w, h), _gen_cv2()


# ---------------------------------------------------------------------------
# Main Workflows: Eval Mode & Visual Demo Mode
# ---------------------------------------------------------------------------

def run_eval_mode(
    args: argparse.Namespace,
    stage1: Stage1Runner,
    stage2: Optional[Stage2Runner],
) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_path = Path(args.eval_gt).resolve()
    gt_frames = load_gt_frames(gt_path, split_filter=args.split)
    if not gt_frames:
        raise RuntimeError(f"未在 {gt_path} (split={args.split}) 中找到任何 GT 帧")

    # 读取 frame_id -> image_path 映射
    meta_file = gt_path / "instance_meta.json" if gt_path.is_dir() else gt_path
    raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    img_rel_map = {str(fr["frame_id"]): str(fr["image_path"]) for fr in raw_meta.get("frames", [])}
    keyframes_dir = Path(args.keyframes_dir).resolve()

    if args.max_frames > 0:
        gt_frames = gt_frames[: args.max_frames]

    pred_frames_list: List[Dict[str, Any]] = []
    pred_frames_map: Dict[str, List[Dict[str, Any]]] = {}
    latencies_ms: List[float] = []
    vis_tiles: List[np.ndarray] = []

    print(f"[eval] 开始评测 {len(gt_frames)} 帧 (split={args.split}, stage2={'ON' if stage2 else 'OFF'})...", flush=True)
    for i, fr in enumerate(gt_frames):
        fid = str(fr["frame_id"])
        rel = img_rel_map.get(fid)
        if not rel:
            continue
        img_path = keyframes_dir / rel
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"无法读取测试图片: {img_path}")
        t0 = time.perf_counter()
        dets = stage1.predict(img)
        if stage2 is not None:
            dets = stage2.refine_detections(img, dets, filter_bg=not args.no_filter_bg, k_max=args.k_max)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i >= 3:  # 跳过前 3 帧预热
            latencies_ms.append(dt_ms)

        pred_frames_list.append({"frame_id": fid, "instances": dets})
        pred_frames_map[fid] = [
            {
                "quad_px": np.asarray(d["quad_px"], dtype=np.float64),
                "validity": 1 if d.get("validity", "armor") == "armor" else 0,
                "readability": 1 if d.get("readability", "readable") == "readable" else 0,
                "identity": str(d.get("identity", "unknown")),
                "color": str(d.get("color", "grey_off")),
                "display": str(d.get("display", "normal")),
                "orientation": str(d.get("orientation", "0deg")),
                "score": d.get("score"),
            }
            for d in dets
        ]

        # 抽样 16 张做可视化对比拼图（绿=GT，红/蓝=预测）
        if len(vis_tiles) < 16 and (i % max(1, len(gt_frames) // 16) == 0):
            vis = draw_detections(img, dets, gts=fr["instances"], header_text=f"{fid} | {dt_ms:.1f}ms | GT={len(fr['instances'])} Pred={len(dets)}")
            vis_tiles.append(vis)

    # 可选：同步评测 Stage 2 ROI 样本（精确测试数字/颜色/背景拒识）
    gt_samples: List[Dict[str, Any]] = []
    pred_samples_map: Dict[str, Dict[str, Any]] = {}
    pred_samples_list: List[Dict[str, Any]] = []
    if args.gt_samples and stage2 is not None:
        s2_manifest = Path(args.gt_samples).resolve()
        s2_root = s2_manifest.parent
        gt_samples = load_samples(s2_manifest, is_pred=False)
        if args.split != "all":
            gt_samples = [s for s in gt_samples if s.get("split") in (None, args.split)]
        raw_s2_rows = {
            str(r["roi_id"]): r
            for r in (json.loads(l) for l in s2_manifest.read_text(encoding="utf-8").splitlines() if l.strip())
        }
        rois_buf: List[np.ndarray] = []
        ids_buf: List[str] = []
        for s in gt_samples:
            rid = str(s["roi_id"])
            row = raw_s2_rows.get(rid)
            if not row:
                continue
            im = cv2.imread(str(s2_root / row["image_path"]), cv2.IMREAD_COLOR)
            if im is None:
                continue
            rois_buf.append(im)
            ids_buf.append(rid)
        if rois_buf:
            s2_outs = stage2.predict_rois(rois_buf)
            for rid, out_d in zip(ids_buf, s2_outs):
                pred_samples_list.append({"roi_id": rid, **out_d})
                pred_samples_map[rid] = {
                    "validity": 1 if out_d["validity"] == "armor" else 0,
                    "readability": 1 if out_d["readability"] == "readable" else 0,
                    "identity": out_d["identity"],
                    "color": out_d["color"],
                    "display": out_d["display"],
                    "orientation": out_d["orientation"],
                }

    # 保存原始预测
    (out_dir / "predictions.json").write_text(
        json.dumps({"frames": pred_frames_list, "samples": pred_samples_list}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 调用 eval_pipeline 核心评测逻辑
    report = evaluate_predictions(
        gt_frames=gt_frames,
        pred_frames=pred_frames_map,
        gt_samples=gt_samples,
        pred_samples=pred_samples_map,
        split_filter=args.split,
        iou_thresh=args.iou_thresh,
    )
    report["tool_version"] = "0.3.0"
    report["name"] = args.name
    report["split_filter"] = args.split
    report["iou_threshold"] = float(args.iou_thresh)
    report["inputs"] = {
        "gt": str(gt_path),
        "pred": str(out_dir / "predictions.json"),
    }
    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        p50 = round(float(np.percentile(arr, 50)), 3)
        p95 = round(float(np.percentile(arr, 95)), 3)
        p99 = round(float(np.percentile(arr, 99)), 3)
        mean_ms = round(float(np.mean(arr)), 3)
        report["latency"] = {
            "device": stage1.device,
            "batch_size": 1,
            "warmup": 3,
            "iterations": int(len(arr)),
            "stage1_included": True,
            "e2e_ms": {"p50": p50, "p95": p95, "p99": p99, "mean": mean_ms},
            "fps_p50": round(1000.0 / max(p50, 1e-6), 1),
        }
    else:
        report["latency"] = {
            "device": stage1.device,
            "batch_size": 1,
            "warmup": 0,
            "iterations": 0,
            "stage1_included": True,
            "e2e_ms": {},
        }

    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_text = render_report_md(report)
    (out_dir / "eval_report.md").write_text(md_text, encoding="utf-8")

    if vis_tiles:
        grid = make_grid(vis_tiles, cols=4, rows=4)
        cv2.imwrite(str(out_dir / "eval_vis_grid.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    loc = report.get("localization", {})
    ap = loc.get("ae_percentiles_px", {})
    ord_m = report.get("keypoint_order", {})
    rec_m = report.get("stratified_recall", {})
    sem_m = report.get("semantic", {})
    lat_m = report.get("latency", {})
    e2e = lat_m.get("e2e_ms", {})
    print(
        f"\n[eval-done] 报告已输出至 {out_dir}\n"
        f"  - 原图四点误差: MPE={loc.get('mpe_px')}px, P95={ap.get('p95')}px, PCK@2px={loc.get('pck_at_2px')}\n"
        f"  - 90°排列/绕序错误率: perm={ord_m.get('keypoint_permutation_error_rate')}, winding={ord_m.get('winding_error_rate')}\n"
        f"  - 召回率: overall={rec_m.get('overall', {}).get('recall')}, dual_plate={rec_m.get('dual_plate', {}).get('simultaneous_recall')}\n"
        f"  - 语义与颜色: digit_macro_f1={sem_m.get('digit_macro_f1')}, color_err={sem_m.get('color_error_rate')}\n"
        f"  - 实测延迟: p50={e2e.get('p50')}ms (≈{lat_m.get('fps_p50')} FPS), p99={e2e.get('p99')}ms\n"
        f"  - 可视化对比拼图: {out_dir / 'eval_vis_grid.jpg'}",
        flush=True,
    )
    return 0


def run_source_mode(
    args: argparse.Namespace,
    stage1: Stage1Runner,
    stage2: Optional[Stage2Runner],
) -> int:
    src = Path(args.source).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"--source 路径不存在: {src}")

    # 1) 单张图片
    if src.is_file() and src.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"无法读取图片: {src}")
        t0 = time.perf_counter()
        dets = stage1.predict(img)
        if stage2 is not None:
            dets = stage2.refine_detections(img, dets, filter_bg=not args.no_filter_bg, k_max=args.k_max)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        vis = draw_detections(img, dets, header_text=f"{src.name} | {dt_ms:.1f}ms | dets={len(dets)}")
        out_img = out_dir / f"vis_{src.name}"
        cv2.imwrite(str(out_img), vis)
        print(f"[vis-img] {out_img} ({dt_ms:.1f}ms, dets={len(dets)})", flush=True)
        for d in dets:
            print(" ", d)
        return 0

    # 2) 图片目录
    if src.is_dir():
        imgs = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if args.max_frames > 0:
            imgs = imgs[: args.max_frames]
        if not imgs:
            raise RuntimeError(f"目录中无图片: {src}")
        vis_dir = out_dir / "vis_images"
        vis_dir.mkdir(parents=True, exist_ok=True)
        tiles: List[np.ndarray] = []
        lat_ms: List[float] = []
        for i, p in enumerate(imgs):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            t0 = time.perf_counter()
            dets = stage1.predict(img)
            if stage2 is not None:
                dets = stage2.refine_detections(img, dets, filter_bg=not args.no_filter_bg, k_max=args.k_max)
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= 2:
                lat_ms.append(dt)
            vis = draw_detections(img, dets, header_text=f"{p.name} | {dt:.1f}ms | dets={len(dets)}")
            cv2.imwrite(str(vis_dir / p.name), vis)
            if len(tiles) < 16:
                tiles.append(vis)
        if tiles:
            cv2.imwrite(str(out_dir / "vis_grid.jpg"), make_grid(tiles, 4, 4))
        p50 = float(np.percentile(lat_ms, 50)) if lat_ms else 0.0
        print(f"[vis-dir] 完成 {len(imgs)} 张 (p50={p50:.1f}ms) -> {vis_dir} & {out_dir / 'vis_grid.jpg'}", flush=True)
        return 0

    # 3) 视频 (.mp4 等)
    fps, (w, h), gen = iter_video_frames(src, stride=max(1, args.stride), max_frames=args.max_frames)
    out_w, out_h = (w // 2, h // 2) if w > 1920 else (w, h)
    out_vid = out_dir / f"vis_{src.stem}.mp4"
    writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), max(10.0, fps / max(1, args.stride)), (out_w, out_h))
    lat_ms = []
    n_done = 0
    for idx, frame in gen:
        t0 = time.perf_counter()
        dets = stage1.predict(frame)
        if stage2 is not None:
            dets = stage2.refine_detections(frame, dets, filter_bg=not args.no_filter_bg, k_max=args.k_max)
        dt = (time.perf_counter() - t0) * 1000.0
        if n_done >= 3:
            lat_ms.append(dt)
        fps_inst = 1000.0 / max(dt, 1e-6)
        vis = draw_detections(frame, dets, header_text=f"f={idx} | {dt:.1f}ms ({fps_inst:.0f} FPS) | dets={len(dets)}")
        if (out_w, out_h) != (w, h):
            vis = cv2.resize(vis, (out_w, out_h), interpolation=cv2.INTER_AREA)
        writer.write(vis)
        n_done += 1
        if n_done % 50 == 0:
            print(f"[vis-video] processed {n_done} frames (last={dt:.1f}ms)", flush=True)
    writer.release()
    p50 = float(np.percentile(lat_ms, 50)) if lat_ms else 0.0
    p99 = float(np.percentile(lat_ms, 99)) if lat_ms else 0.0
    print(f"[vis-video] 完成 {n_done} 帧 (p50={p50:.1f}ms, p99={p99:.1f}ms) -> {out_vid}", flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 1 + Stage 2 一键端到端推理、可视化与非-mAP 定量评测工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--stage1", type=Path, required=True, help="Stage 1 权重 (.pt 或 .onnx)")
    p.add_argument("--stage2", type=Path, default=None, help="可选：Stage 2 权重 (.pt 或静态 .onnx)")
    p.add_argument("--imgsz", type=int, default=896, help="Stage 1 推理最大边尺寸（e0=640, e1/e2=896）")
    p.add_argument("--conf", type=float, default=0.25, help="Stage 1 置信度阈值")
    p.add_argument("--iou", type=float, default=0.55, help="Stage 1 NMS IoU 阈值")
    p.add_argument("--device", default="auto", help="auto / 0 / cpu")
    p.add_argument("--k-max", type=int, default=12, help="每帧送入 Stage 2 的最大候选数")
    p.add_argument("--no-filter-bg", action="store_true", help="禁用 Stage 2 背景拒识过滤")
    # 模式 1：定量评测
    p.add_argument("--eval-gt", type=Path, default=None, help="模式 1：GT instance_meta.json 或 Stage1 导出目录")
    p.add_argument("--gt-samples", type=Path, default=None, help="可选：Stage 2 stage2_manifest.jsonl 评测样本")
    p.add_argument("--keyframes-dir", type=Path, default=Path("outputs/keyframes"), help="原图根目录")
    p.add_argument("--split", default="test", help="评测划分（test/val/train/all）")
    p.add_argument("--iou-thresh", type=float, default=0.5, help="评测匹配 IoU 阈值")
    p.add_argument("--name", default="e2_eval", help="评测报告标题")
    # 模式 2：图片 / 目录 / 视频可视化
    p.add_argument("--source", type=Path, default=None, help="模式 2：单张图片、图片目录或 .mp4 视频路径")
    p.add_argument("--stride", type=int, default=2, help="视频抽帧步长（仅视频模式生效）")
    p.add_argument("--max-frames", type=int, default=0, help="最多处理帧数（0=全部）")
    p.add_argument("--out-dir", type=Path, default=Path("runs/infer_eval"), help="输出目录")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.eval_gt is None and args.source is None:
        parser.error("必须指定 --eval-gt（定量评测）或 --source（图片/目录/视频可视化）之一")
    stage1 = Stage1Runner(args.stage1, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device)
    stage2 = Stage2Runner(args.stage2, device=args.device) if args.stage2 is not None else None
    if args.eval_gt is not None:
        return run_eval_mode(args, stage1, stage2)
    return run_source_mode(args, stage1, stage2)


if __name__ == "__main__":
    sys.exit(main())
