# 3. 训练与 ONNX 导出流程指南（Stage 1 + Stage 2）

本项目采用**解耦两阶段架构**，训练完成后产出两个轻量化部署模型：
- **Stage 1（`YOLO26n-pose` / `YOLO11n-pose`，~2.9M 参数）**：`896×672` 精确 4:3 零黑边输入，输出全图装甲板 4 个虚拟交点 `P0–P3` + 粗颜色；
- **Stage 2（`Stage2Net` Tiny-CNN，~79K 参数）**：`48×48` 原图透视矫正输入，解耦输出 6 个头（数字/图案、精确颜色、真假装甲板、可读性拒识、显示状态、朝向）。

---

## 3.1 GPU 环境确认（以本机 RTX 3060 6GB 为例）

若 `.venv` 中当前为 CPU 版 PyTorch，开训前先替换为 CUDA 版：

```bash
# 替换为 CUDA 版 PyTorch（不影响系统或其他 conda 环境）
uv pip install --python .venv/bin/python --reinstall torch torchvision \
    --index-url https://download.pytorch.org/whl/cu126

# 验证 GPU 可用
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

### 训练耗时与显存参考（RTX 3060 6GB）
- **Stage 1（`896×672`，`--batch 8`，100 epochs）**：约 **15–30 分钟**，显存占用约 `3.5–4.5 GB`（6GB 显存建议 `--batch 8` 防 OOM）；
- **Stage 2（`48×48`，`--batch-size 64`，30 epochs）**：约 **15–30 秒**，显存占用 `< 0.5 GB`。

---

## 3.2 Stage 1 训练与静态 ONNX 导出

`tools/train_stage1.py` 内置三档消融预设（`--exp e0|e1|e2`），并强制锁定安全增强（`flipud=0.0`, `fliplr=0.5` 配 `flip_idx=[1,0,3,2]`, `degrees=20.0`, `hsv_h=0.015`）：
- `e0`：`640×640` 单阶段联合分类对照基线；
- `e1`：`896×672` 单阶段联合分类对照基线；
- `e2`（**推荐主方案**）：`896×672` 精确 4:3 无数字仅颜色+四点检测器。

```bash
# 1) 训前 Dry-run 体检（几秒完成，校验 dataset.yaml、4 关键点头、flip_idx 与安全锁）
.venv/bin/python tools/train_stage1.py \
    --exp e2 \
    --data outputs/datasets/stage1_stage1_agnostic_video_holdout/dataset.yaml \
    --model weights/yolo26n-pose.pt --dry-run

# 2) 正式训练并自动导出静态 ONNX（RTX 3060 6GB 推荐 --batch 8；可换 --model weights/yolo11n-pose.pt 对照）
.venv/bin/python tools/train_stage1.py \
    --exp e2 \
    --data outputs/datasets/stage1_stage1_agnostic_video_holdout/dataset.yaml \
    --model weights/yolo26n-pose.pt --epochs 100 --batch 8 --device 0 \
    --export-onnx outputs/runs/stage1/e2_static_896x672.onnx

# 3) （可选）事后单独重新导出静态 Shape ONNX（[1, 3, 672, 896]）
.venv/bin/python tools/export_stage1_onnx.py \
    --exp e2 --model outputs/runs/stage1/e2_stage1_agnostic/weights/best.pt \
    --out outputs/runs/stage1/e2_static_896x672.onnx
```

训练产出：
- 最佳权重：`outputs/runs/stage1/e2_stage1_agnostic/weights/best.pt`
- 部署模型：`outputs/runs/stage1/e2_static_896x672.onnx`（静态 `[1, 3, 672, 896]`）

---

## 3.3 Stage 2 训练与静态 Batch ONNX 导出

```bash
.venv/bin/python tools/train_stage2.py \
    --manifest outputs/datasets/stage2_manifest.jsonl \
    --out-dir outputs/runs/stage2 \
    --epochs 30 --batch-size 64 --onnx-batch-size 8 --device auto
```

训练产出：
- 最佳权重：`outputs/runs/stage2/checkpoints/best_stage2.pt`
- 部署模型：`outputs/runs/stage2/stage2_static_batch8.onnx`（静态 `[8, 3, 48, 48]`，可直接用于 OpenVINO / TensorRT 批量推理）
- 训练报告：`outputs/runs/stage2/train_stage2_report.json`（含每轮 `identity Macro-F1`、`color_acc`、`validity AUROC` 与 `background_fp_rate`）

> 提示：若需让 Stage 2 同时覆盖缺失类 `{2, 5, outpost, base, unknown}` 与 `Off/Flash` 状态，将 `outputs/datasets/stage2_manifest.jsonl` 与 `outputs/datasets_generalized/stage2_manifest.jsonl` 合并后传入 `--manifest` 即可。
