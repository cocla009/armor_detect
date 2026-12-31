# 2. 数据增强与泛化流程指南（基础导出 → 物理泛化引擎 → 训前集成自检）

本指南覆盖零泄漏基础数据集导出、缺失类别与赛场恶劣环境（暗场、6mm 小尺度、剧烈动态模糊、PWM 扫描暗带）数据泛化，以及开训前的全量集成验收。

---

## 2.1 Step 3：零泄漏基础数据导出（Stage 1 + Stage 2 ROI）

```bash
# 导出 E2 主方案基础集（Stage 1 无数字颜色+四点 + Stage 2 48x48 多任务 ROI）
.venv/bin/python src/armor_vision/data/export_datasets.py \
    --annotations outputs/bootstrap_labels/bootstrap_annotations.jsonl \
    --gold-labelme-dir outputs/bootstrap_labels/gold_review/labelme \
    --keyframes-dir outputs/keyframes \
    --out-dir outputs/datasets \
    --split video_holdout \
    --mode stage1_agnostic
```

**内置防坑与增强机制**：
- **防半标注投毒**：含任意 `unverified_bbox=true` 或 `tier_ignore` 框的未复核帧自动从 Stage 1 剔除；仅纯净 `Silver` 与完整 `Gold` 进入 Stage 1；
- **防 Stage 2 训练分布失配**：导出 `48×48` 原图矫正 ROI（保留 12%–15% 边框外光晕上下文）时，自动生成**相关角点扰动 ROI**（单边整体平移、相邻两角同偏、梯形畸变）；
- **困难负样本**：自动裁取顶部黄/白血条灯带、随机背景与**上下倒置镜像装甲板（地板反光鬼影）**标为 `background`；
- **切换划分/模式**：可将 `--split` 改为 `loco_holdout_5m`（跨焦距留一 5m 测试）或 `lodo_holdout_digit4`（留一真实 4 号）；将 `--mode` 改为 `joint` 导出 E0/E1 单阶段对照集。

---

## 2.2 Step 4：物理数据泛化引擎与 LODO 闭环验证

面向仓库单一背景、缺失类别 `{2, 5, outpost, base, unknown, Off/Grey, Hit-Flash}` 以及赛场激烈动态模糊，执行以下两条独立命令：

```bash
# 1) 生成泛化增强数据集（outputs/datasets_generalized/）与 3 张高分辨质检拼图（outputs/generalized_qa/qa_*_grid.jpg）
.venv/bin/python tools/build_generalized_dataset.py \
    --gold-labelme-dir outputs/bootstrap_labels/gold_review/labelme \
    --keyframes-dir outputs/keyframes \
    --split video_holdout \
    --out-dir outputs/datasets_generalized \
    --qa-dir outputs/generalized_qa \
    --samples-per-split 200 \
    --stage2-samples-per-split 800

# 2) 运行 LODO（留出真实 4 号）闭环泛化验证，输出 outputs/lodo_validation_report.json
.venv/bin/python tools/build_generalized_dataset.py \
    --run-lodo-check \
    --lodo-report outputs/lodo_validation_report.json
```

> 若有实拍暗场赛场背景图，可在第 1 条命令中附加 `--bg-dir <背景图目录>` 替换程序化暗场背景。

### 泛化引擎覆盖的三大物理模块
1. **真实板 Digit-Swap（`src/armor_vision/synth/dot_matrix_swap.py`）**：按官方高清图真实点阵栅格精确擦除旧数字与残余光晕，还原 `d2/d4/d5` 粗笔画字模及 **`base`（三塔城堡）/ `outpost`（瞭望塔）单灯珠对称轮廓**，同时合成 `Off/Grey` 熄灭态与 `Hit-Flash` 受击白闪态。
2. **剧烈对抗动态模糊（`src/armor_vision/augment/violent_motion_blur.py`）**：全部在线性光 HDR 空间执行且严格零相位/质心对齐（误差 `< 0.01 px`）：
   - **体制 A**：仅前景小陀螺模糊（核长 8–36 px，背景清晰）；
   - **体制 B**：云台高速急甩长核直线/微弯贝塞尔 HDR 霓虹拖影（核长 5–42 px）；
   - **体制 C**：PWM 频闪 × 高速运动耦合断续光轨；
   - 超阈值糊帧自动降级为 `readability=unreadable`，训练模型合法拒识。
3. **暗场赛场 Copy-Paste（`src/armor_vision/synth/dark_arena_compose.py`）**：暗场重光照、6mm 远距小尺度（`14–48 px`）、双板近邻同框、单角深色遮挡、红蓝场地灯带与地板倒置镜像鬼影。

### 目视检查泛化质量

```bash
eog outputs/generalized_qa/qa_digit_swap_grid.jpg \
    outputs/generalized_qa/qa_motion_blur_grid.jpg \
    outputs/generalized_qa/qa_dark_arena_copypaste_grid.jpg &
```

---

## 2.3 Step 5（训练前必跑）：全量 16 项集成自检

在所有数据生成完毕、正式启动训练之前，运行全量集成测试：

```bash
.venv/bin/pytest -v tests/test_step3_smoke.py tests/test_step4_smoke.py
```

确认 **16/16 全部 `PASSED`**（验证零泄漏导出、防投毒、Digit-Swap 官方字模、三体制动态模糊零相位对齐、LODO 闭环、Stage 2 负样本掩膜与 ONNX 导出），即可进入 [3. 训练流程指南](./03_training_workflow.md)。
