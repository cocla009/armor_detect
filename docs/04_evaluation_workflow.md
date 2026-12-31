# 4. 模型验证与可视化评测流程指南

本项目严禁仅以 COCO mAP / OKS 评判模型好坏，必须使用 `tools/infer_and_eval.py` 串联 **Stage 1 + Stage 2** 完成**定量非-mAP 硬核打分**与**可视化图/视频检验**（同时支持 `.pt` 权重与 `.onnx` 模型）。

---

## 4.1 一键定量评测 `test` 集 + 输出 4×4 对比拼图

```bash
.venv/bin/python tools/infer_and_eval.py \
    --stage1 outputs/runs/stage1/e2_stage1_agnostic/weights/best.pt \
    --stage2 outputs/runs/stage2/checkpoints/best_stage2.pt \
    --eval-gt outputs/datasets/stage1_stage1_agnostic_video_holdout/instance_meta.json \
    --gt-samples outputs/datasets/stage2_manifest.jsonl \
    --keyframes-dir outputs/keyframes \
    --split test \
    --out-dir outputs/runs/eval_e2
```

### 查看成绩单与对比拼图

```bash
# 查看完整 Markdown 评测报告
cat outputs/runs/eval_e2/eval_report.md

# 查看 4×4 可视化对比拼图（绿框=真值四点，红/蓝框=模型预测四点与颜色/数字）
eog outputs/runs/eval_e2/eval_vis_grid.jpg &
```

### 重点关注的核心验收指标
1. **原图四点定位精度**：`MPE`、`P50 / P95 / P99 (px)`、`PCK@1px / PCK@2px` 与四边系统性偏移 `edge_bias_px`（在 4K 原图下 `MPE < 2.0 px` 折算至海康 016 的 1440×1080 仅 `< 0.75 px`）；
2. **90°/180° 排列与绕序错误率**：`keypoint_permutation_error_rate` 与 `winding_error_rate` **验收目标必须为 `0.0%`**；
3. **分层召回率**：按表观宽分桶（`<30 / 30–60 / 60–100 / >100 px`）、侧视倾角分桶（`w/h < 0.65`）与**双板同框同时召回率**；
4. **语义与颜色指标**：`Digit Macro-F1`、`Color Error Rate`（目标 `< 0.5%`）、`Background / Unknown` 误接受率与 `Readability` 拒识覆盖率；
5. **端到端实测延迟**：排除预热后的 `p50 / p95 / p99 (ms)` 与等效 FPS。

---

## 4.2 一键对任意图片 / 目录 / `.mp4` 视频做可视化推理

```bash
# 1) 对一段视频跑端到端推理，输出带 P0-P3 四点 + 颜色 + 数字 + 实时 FPS 的演示视频
.venv/bin/python tools/infer_and_eval.py \
    --stage1 outputs/runs/stage1/e2_stage1_agnostic/weights/best.pt \
    --stage2 outputs/runs/stage2/checkpoints/best_stage2.pt \
    --source data/焦距24mm、距离≈3m、相机高度≈60cm平视/红方/3号/1.mp4 \
    --out-dir outputs/runs/vis_demo --stride 2 --max-frames 300

# 2) 对单张图片或图片目录推理
.venv/bin/python tools/infer_and_eval.py \
    --stage1 outputs/runs/stage1/e2_stage1_agnostic/weights/best.pt \
    --stage2 outputs/runs/stage2/checkpoints/best_stage2.pt \
    --source outputs/keyframes/frames/f24_d3m_flat_red_d3_v1_f000155.jpg \
    --out-dir outputs/runs/vis_demo
```

> 若要直接验证导出的 ONNX 部署模型，只需把 `--stage1` / `--stage2` 路径替换为 `.onnx` 文件（如 `outputs/runs/stage2/stage2_static_batch8.onnx`）即可。
