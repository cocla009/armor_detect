# RoboMaster 新款点阵屏幕装甲板神经网络识别系统 (`Armor_detect`)

面向 **RoboMaster 2026/2027 新款点阵屏幕装甲板** 的端到端数据工程、神经网络识别、物理泛化增强与非-mAP 硬核评测框架，支持输出 **规范四点关键点（虚拟直线中心脊交点）+ 中心数字/图案（含开放集 `Unknown`）+ 阵营颜色（`Red / Blue / Grey_Off`）**，并一键导出静态 Shape ONNX 模型用于边缘端（OpenVINO / TensorRT）部署。

> 完整技术调研、对抗思考、6mm+海康016 光学测算与官方硬件实貌分析见：[RoboMaster_DotMatrix_Armor_Recognition_Proposal.md](./docs/RoboMaster_DotMatrix_Armor_Recognition_Proposal.md)

---

## 1. 项目内容

新款点阵装甲板相比传统“双竖灯条 + 贴纸”发生了结构性变化：受击面为 **`111 mm × 96 mm` 45° 斜切角八边形**（直段 `101 mm × 86 mm`，四角 `5 mm` 45° 切角），由**离散 LED 灯珠串边框 + 内部自发光点阵数字/图案**组成，且顶置高亮黄/白血条灯带，在高速小陀螺旋转与强动态模糊下极易出现透视塌缩、PWM 扫描暗带与 90° 角点翻转。

本项目围绕实车 **海康 016（MV-CS016-10UC / MV-CA016-10UC，1440×1080 精确 4:3，3.45µm 全局快门）+ 6mm 镜头**，完整构建了四大核心模块：

1. **视频体检、运动自适应抽帧与零泄漏多维划分**：自动探测解码器并体检 4K HEVC 编码与 4:2:0 色度半采样域差，按 24 桶配额均衡抽帧（绝不丢弃模糊帧），生成 `video_holdout / loco_holdout_5m / lodo_holdout_digit4 / gold_seed_candidates` 严格零泄漏划分。
2. **离线亚像素四点预标与 AI 辅助标注闭环**：外围彩晕去黄血条 + 主通道切向平滑光度中心脊 + RANSAC/Huber-IRLS 四直线延长虚拟交点求解（4K 坐标四边残差 `P50 = 0.19 px`，内置对边平行度硬校验），输出 `Silver / Review / Ignore` 三级标签，无缝对接 `X-AnyLabeling` / `CVAT` / `Labelme` 滚雪球精修。
3. **物理数据泛化与剧烈动态模糊引擎**：按官方高清图还原 `d2/d4/d5` 及 `base / outpost` 单灯珠对称轮廓（Digit-Swap）+ `Off/Grey` / `Hit-Flash` 状态，叠加三体制线性光 HDR 剧烈动态模糊（仅前景小陀螺模糊、长核/微弯贝塞尔拖影、PWM 虚线光轨，零相位质心误差 `< 0.01 px`）与暗场赛场 Copy-Paste，并支持 LODO 真实 4 号闭环验证。
4. **解耦两阶段神经网络训练、静态 ONNX 导出与硬核验证**：
   - **Stage 1（`YOLO26n-pose` / `YOLO11n-pose`，`896×672` 精确 4:3）**：全图定位 4 点虚拟交点 + 粗颜色；
   - **Stage 2（`Stage2Net` Tiny-CNN，~79K 参数，`48×48` 原图矫正 ROI）**：解耦输出 `identity / color / validity / readability / display / orientation` 6 个头；
   - **统一非-mAP 评测与视频可视化**：一键输出原图四点误差、90° 置换/绕序错误率、分尺度与双板同时召回、Digit Macro-F1、Color Error Rate、实测延迟与可视化对比视频/拼图。

---

## 2. 项目架构

### 2.1 模型与数据流水线架构

```mermaid
flowchart LR
    A["原始 4K 视频<br/>data/ (38 mp4)"] --> B["tools/prepare_keyframes.py<br/>视频体检 + 运动自适应抽帧<br/>+ 防泄漏多维划分"]
    B --> C["tools/bootstrap_4pt_labels.py<br/>离散灯珠中心脊 RANSAC/IRLS<br/>4直线虚拟交点预标 (Silver/Gold)"]
    C --> D["src/armor_vision/data/export_datasets.py<br/>零泄漏数据导出器"]
    C --> E["tools/build_generalized_dataset.py<br/>Digit-Swap + 剧烈动态模糊<br/>+ 暗场 Copy-Paste + LODO 验证"]
    D --> F["tools/train_stage1.py<br/>Stage 1: YOLO-Pose<br/>(896x672, 4点+粗颜色)"]
    E --> F
    D --> G["tools/train_stage2.py<br/>Stage 2: Tiny-CNN (~79K)<br/>(48x48, 6解耦头: 数字/颜色/拒识)"]
    E --> G
    F --> H["tools/export_stage1_onnx.py<br/>静态 ONNX [1,3,672,896]"]
    G --> I["Stage 2 静态 ONNX<br/>[8,3,48,48]"]
    F --> J["tools/infer_and_eval.py<br/>一键非-mAP 打分 + 视频可视化"]
    G --> J
```

### 2.2 代码目录结构

```text
Armor_detect/
├── README.md                                           # 项目总览与使用索引（本文件）
├── .gitignore                                          # 忽略 outputs/、weights/、data/ 等大文件
├── pyproject.toml                                      # armor-vision 本地包配置
├── requirements.txt                                    # 数据工程与视频解码基础依赖
├── requirements_train.txt                              # 训练、ONNX 导出与测试依赖
├── docs/                                               # 技术方案与分阶段操作指南
│   ├── RoboMaster_DotMatrix_Armor_Recognition_Proposal.md  # 完整技术方案与硬件实貌文档
│   ├── 01_labeling_workflow.md                         # 1. 标注流程（含 AI 辅助标注方案）
│   ├── 02_augmentation_workflow.md                     # 2. 数据增强与泛化流程（含训前自检）
│   ├── 03_training_workflow.md                         # 3. 训练与静态 ONNX 导出流程
│   └── 04_evaluation_workflow.md                       # 4. 模型验证与可视化评测流程
├── src/armor_vision/                                   # 核心算法与数据工程库
│   ├── labels.py                                       # 统一类别字典、颜色/状态映射与关键点翻转索引
│   ├── data/export_datasets.py                         # 零泄漏 Stage 1/2 数据导出（含扰动与困难负样本）
│   ├── augment/
│   │   ├── optical_aug.py                              # 线性光曝光/光晕/PWM暗带/6mm跨焦距缩放与桶形畸变
│   │   └── violent_motion_blur.py                      # 三体制剧烈对抗动态模糊（零相位质心同步）
│   ├── synth/
│   │   ├── dot_matrix_swap.py                          # 官方栅格 Digit-Swap（含基地/前哨站与 Off/Flash）
│   │   └── dark_arena_compose.py                       # 暗场重光照、6mm 小尺度、双板与地板鬼影合成
│   └── models/stage2_net.py                            # Stage 2 ~79K 轻量多任务 CNN、掩膜损失与 ONNX 导出
├── tools/                                              # 可执行 CLI 工具脚本
│   ├── prepare_keyframes.py                            # 视频体检 + 运动自适应抽帧 + 防泄漏划分
│   ├── bootstrap_4pt_labels.py                         # 离线 RANSAC/IRLS 虚拟交点预标与 Gold 复核包
│   ├── build_generalized_dataset.py                    # 泛化数据构建、质检拼图与 LODO 闭环验证
│   ├── train_stage1.py                                 # Stage 1 YOLO-Pose 训练封装（E0/E1/E2 预设）
│   ├── export_stage1_onnx.py                           # Stage 1 静态 Shape ONNX 导出与校验
│   ├── train_stage2.py                                 # Stage 2 Tiny-CNN 训练与静态 ONNX 导出
│   ├── eval_pipeline.py                                # E0/E1/E2 统一非-mAP 硬核评测核心
│   └── infer_and_eval.py                               # Stage 1+2 一键端到端推理、视频可视化与自动打分
├── tests/                                              # 自动化冒烟与防回归单元测试
│   ├── test_step3_smoke.py                             # Step 3 全部核心逻辑与防投毒/掩膜回归测试（11 项）
│   └── test_step4_smoke.py                             # Step 4 Digit-Swap/动态模糊/暗场/LODO 闭环测试（5 项）
├── data/                                               # 原始未标注 4K 视频（只读输入，38 个 .mp4）
├── weights/                                            # 预训练底座权重（如 yolo26n-pose.pt）
└── outputs/                                            # 所有流水线生成产物（统一收口，已 gitignore）
    ├── keyframes/                                      # Step 1 抽帧图像、体检报告与防泄漏 splits
    ├── bootstrap_labels/                               # Step 2 自动预标 JSONL、Gold 复核包与质检图
    ├── datasets/                                       # Step 3 导出的 Stage 1/2 基础训练集
    ├── datasets_generalized/                           # Step 4 物理泛化增强数据集
    ├── generalized_qa/                                 # Step 4 泛化质检拼图（4×4 高清图）
    ├── lodo_validation_report.json                     # Step 4 LODO 真实 4 号闭环验证报告
    └── runs/                                           # Stage 1/2 训练权重、ONNX 模型与评测报告
```

---

## 3. 环境配置

### 3.1 基础要求
- **操作系统**：Linux（推荐 Ubuntu 20.04 / 22.04+）
- **Python**：`>= 3.10`（当前工作区 `.venv` 已配置 Python 3.10）
- **硬件**：数据工程与单元测试可在 CPU 运行；正式训练建议使用带 NVIDIA GPU（CUDA）的本机或服务器（本机 RTX 3060 6GB 全套训练仅需约 20–30 分钟）。

### 3.2 安装依赖

```bash
# 1. 创建并激活虚拟环境（若工作区已有 .venv 可跳过创建）
python3 -m venv .venv
source .venv/bin/activate

# 2. 安装数据工程与视频解码依赖（PyAV 内置 FFmpeg，支持 8/10-bit HEVC 4K 解码）
pip install -r requirements.txt

# 3. 安装训练、ONNX 导出与评测依赖
#    注：在 GPU 训练机上请按实际 CUDA 版本安装对应 GPU 版 PyTorch（例如 cu126）
pip install -r requirements_train.txt

# 4. 以可编辑模式安装本项目 armor-vision 包
pip install --no-build-isolation --no-deps -e .
```

### 3.3 环境自检（无需先生成数据）

```bash
# 1) 检查核心依赖与本地包导入
.venv/bin/python -c "import av, cv2, numpy, PIL, torch, ultralytics, onnx, armor_vision; print('ENV OK:', torch.__version__, ultralytics.__version__)"

# 2) 运行不依赖外部数据的 10 项核心单元测试（光学增强/剧烈模糊/模型前向/ONNX导出/评测器）
.venv/bin/pytest -v tests/test_step3_smoke.py tests/test_step4_smoke.py \
    -k "not export_stage1 and not excludes_unverified and not digit_swap and not dark_arena and not lodo and not generated_qa"
```

> 注：其余 6 项测试属于**端到端数据集成测试**，请在完成文档 1、2 的数据生成后，按 [2. 数据增强与泛化流程](./docs/02_augmentation_workflow.md#23-step-5训练前必跑全量-16-项集成自检) 执行全量 16 项 `pytest`。

---

## 4. 如何使用（流程文档索引）

所有操作均在项目根目录 `/home/cocla009/workspace/Armor_detect` 下按顺序执行，详细命令、参数说明与质检方式请查阅 `docs/` 对应文档：

| 序号 | 流程文档 | 核心内容 |
| :---: | :--- | :--- |
| **1** | **[标注流程索引 (`docs/01_labeling_workflow.md`)](./docs/01_labeling_workflow.md)** | 原始视频 4 层目录规范、视频体检与运动自适应抽帧、离线 RANSAC/IRLS 亚像素虚拟交点预标、极窄 `Silver` 专项抽检，以及 **AI 辅助标注（`X-AnyLabeling` 首选 / `CVAT` / `Labelme`）与滚雪球精修方案** |
| **2** | **[数据增强流程索引 (`docs/02_augmentation_workflow.md`)](./docs/02_augmentation_workflow.md)** | 零泄漏基础数据导出（Stage 1 + Stage 2 ROI 与困难负样本）、物理泛化引擎（官方栅格 Digit-Swap + 三体制剧烈动态模糊 + 暗场 Copy-Paste）、LODO 真实 4 号闭环验证，以及**训练前全量 16 项 `pytest` 自检** |
| **3** | **[训练流程索引 (`docs/03_training_workflow.md`)](./docs/03_training_workflow.md)** | 本地 GPU（RTX 3060 6GB）CUDA PyTorch 切换与显存/耗时参考、Stage 1（`YOLO26n-pose / YOLO11n-pose`，`896×672`）训练与静态 ONNX 导出、Stage 2（`Stage2Net`，`48×48`）训练与静态 Batch ONNX 导出 |
| **4** | **[验证流程索引 (`docs/04_evaluation_workflow.md`)](./docs/04_evaluation_workflow.md)** | 使用 `tools/infer_and_eval.py` 一键在 `test` 集上执行非-mAP 硬核定量打分、查看 `eval_report.md` 与 4×4 对比拼图，以及对任意图片/目录/`.mp4` 视频跑带四点/颜色/数字/FPS 的可视化推理 |
