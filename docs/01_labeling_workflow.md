# 1. 标注流程指南（数据准备 → 自动预标 → AI 辅助精修）

本指南覆盖从原始录制视频到高质量四点关键点（`P0=TL, P1=TR, P2=BR, P3=BL` 虚拟直线中心脊交点）标注的完整流程。

---

## 1.1 原始视频目录与命名规范（后续补拍必读）

脚本 `tools/prepare_keyframes.py` 直接从 `data/` 目录层级解析 100% 准确的弱标签，**必须严格按 4 层结构存放**：

```text
data/
└── <机位配置目录>/              # 第 1 层：必须包含 "焦距Nmm" 与 "距离≈Nm"
    └── <红方|蓝方>/             # 第 2 层：严格为 "红方" 或 "蓝方"
        └── <编号目录>/          # 第 3 层：严格为 "1号" / "3号" / "4号" / "7号"
            └── <视频名>.mp4     # 第 4 层：仅限英文/数字/下划线/短横线/点（如 1.mp4, spin_01.mp4）
```

**注意事项**：
- **内置机位映射**（见 `tools/prepare_keyframes.py` 中的 `SETUP_FOCAL_DIST_MAP`）：`(15mm, 5m) -> f15_d5m_flat`、`(24mm, 2m) -> f24_d2m_top`、`(24mm, 3m) -> f24_d3m_flat`。
- **同桶建议录 2–3 段独立视频**：便于按完整视频切分 `train/val/test`，无需牺牲 3 秒时间隔离带。
- **后续补拍 6mm 镜头或新兵种（`2号/5号/前哨站/基地`）**：按同样 4 层结构建目录，并在 `tools/prepare_keyframes.py` 顶部常量区登记新机位与编号即可无缝接入。

---

## 1.2 Step 1：视频体检、运动自适应抽帧与防泄漏划分

```bash
# 1) 纯体检模式（不抽帧，输出 outputs/keyframes/dataset_audit.json 与 dataset_audit.md）
.venv/bin/python tools/prepare_keyframes.py \
    --data-dir data --out-dir outputs/keyframes --audit-only

# 2) 全量运动自适应抽帧（6000 帧、24 桶均衡、8 进程、支持断点续跑）+ 防泄漏划分
.venv/bin/python tools/prepare_keyframes.py \
    --data-dir data --out-dir outputs/keyframes \
    --target-frames 6000 --workers 8 --seed 42

# 3) 仅基于已有 manifest.jsonl 重建划分与校验（约 2 秒）
.venv/bin/python tools/prepare_keyframes.py --out-dir outputs/keyframes --splits-only
```

主要产出：
- `outputs/keyframes/dataset_audit.md`：编码、帧率、4:2:0 色度半采样与 ISP 域差体检报告；
- `outputs/keyframes/preview_grid.jpg`：4×4 抽帧目视总览拼图；
- `outputs/keyframes/splits/{video_holdout,loco_holdout_5m,lodo_holdout_digit4,gold_seed_candidates}.json`：严格零时间泄漏（同视频跨 split ≥ 3.0s 隔离带）的多维划分。

---

## 1.3 Step 2：离线 RANSAC/IRLS 亚像素虚拟交点预标

```bash
# 1) 先在 500 张 Gold 种子帧上预标并生成 LabelMe/X-AnyLabeling 复核包
.venv/bin/python tools/bootstrap_4pt_labels.py \
    --keyframes-dir outputs/keyframes --out-dir outputs/bootstrap_labels \
    --only-gold --workers 8 --seed 42

# 2) 对全部 6000 帧运行全量预标（获取 ~1400+ 帧零投毒高精度 Silver 集）
.venv/bin/python tools/bootstrap_4pt_labels.py \
    --keyframes-dir outputs/keyframes --out-dir outputs/bootstrap_labels \
    --workers 8 --seed 42
```

### 质检拼图与极窄 `Silver` 专项抽检

```bash
# 查看 3 张放大质检拼图（左右方向键切换）
eog outputs/bootstrap_labels/qa_silver_grid.jpg \
    outputs/bootstrap_labels/qa_review_grid.jpg \
    outputs/bootstrap_labels/qa_dual_plate_grid.jpg &

# 查看统计报告
cat outputs/bootstrap_labels/bootstrap_report.md

# 专项抽检 Silver 中最窄（w/h 最小、最疑似侧视/遮挡截短）的前 16 个实例并拼图查看
.venv/bin/python -c "
import json, cv2, numpy as np
from pathlib import Path
rows = [json.loads(l) for l in open('outputs/bootstrap_labels/bootstrap_annotations.jsonl')]
cands = []
for r in rows:
    if r.get('tier') != 'silver': continue
    for inst in r.get('instances', []):
        q = np.asarray(inst.get('quad_px', []), dtype=np.float64)
        if q.shape != (4, 2): continue
        w = 0.5 * (np.linalg.norm(q[1]-q[0]) + np.linalg.norm(q[2]-q[3]))
        h = 0.5 * (np.linalg.norm(q[3]-q[0]) + np.linalg.norm(q[2]-q[1]))
        cands.append((w / max(h, 1e-6), r['frame_id'], r['image_path'], q))
cands.sort(key=lambda x: x[0])
tiles = []
for asp, fid, ip, q in cands[:16]:
    img = cv2.imread(str(Path('outputs/keyframes') / ip))
    H, W = img.shape[:2]
    x0, y0 = q.min(axis=0); x1, y1 = q.max(axis=0)
    pad = max(x1 - x0, y1 - y0) * 0.45
    cx0, cy0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    cx1, cy1 = min(W, int(x1 + pad)), min(H, int(y1 + pad))
    crop = img[cy0:cy1, cx0:cx1].copy()
    pts = (q - [cx0, cy0]).astype(np.int32)
    cv2.polylines(crop, [pts], True, (0, 255, 0), 2)
    for i, (px, py) in enumerate(pts):
        cv2.circle(crop, (int(px), int(py)), 4, (0, 0, 255), -1)
        cv2.putText(crop, f'P{i}', (int(px)+4, int(py)-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tile = cv2.resize(crop, (320, 320))
    cv2.putText(tile, f'w/h={asp:.2f} {fid[-14:]}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
    tiles.append(tile)
while len(tiles) < 16: tiles.append(np.zeros((320, 320, 3), dtype=np.uint8))
grid = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, 16, 4)])
cv2.imwrite('outputs/bootstrap_labels/qa_silver_narrowest16.jpg', grid)
print('已生成 outputs/bootstrap_labels/qa_silver_narrowest16.jpg')
"
eog outputs/bootstrap_labels/qa_silver_narrowest16.jpg &
```

---

## 1.4 AI 辅助标注工具选型与滚雪球精修方案

### 工具选型推荐（针对点阵装甲板四点任务）

| 工具 | 推荐度 | 适用场景 |
| :--- | :---: | :--- |
| **`X-AnyLabeling`**（`CVHub520/X-AnyLabeling`） | ⭐⭐⭐⭐⭐ **首选** | 原生兼容本项目的 LabelMe JSON 格式；中文界面、缩放顺滑、支持导入自训练 ONNX 模型批量预标注，最适合单人/小组精修与滚雪球迭代。 |
| **`CVAT`**（`cvat-ai/cvat`） | ⭐⭐⭐⭐ | 适合战队 3–5 人协作，或未来用**海康 016 + 6mm 补拍暗场连续视频**时使用“关键帧自动插值”减少重复标框。 |
| **`Labelme`**（`wkentaro/labelme`） | ⭐⭐⭐ | 轻量级兜底工具，适合少量帧快速核对。 |

### ⚠️ AI 标注核心避坑红线
- **严禁使用内置通用模型（SAM / Grounding DINO / 通用检测 YOLO）直接生成点阵装甲板标签**：通用模型只能给出外轮廓分割或轴对齐矩形，无法表达本项目的**“45° 斜切角四条发光直边延长虚拟交点 + 严格顺时针 `P0–P3` 绕序”**，会直接破坏 PnP 亚像素精度。
- **标点两原则**：
  1. **轻度遮挡（如挡泥板切住一角）**：采用穿透遮挡（Amodal）标法，按 4 条发光直边延长交点标在真实物理投影位置（哪怕点落在挡泥板像素上）；
  2. **极端侧视细缝（>70°、`w/h < 0.35`）**：不必强行手标，直接保持 `tier_ignore` 跳过即可。

### 推荐的半自动“滚雪球”迭代闭环

```text
1. 全量 Step 2 自动产出 ~1,400+ 张高纯度 Silver 帧（0 人工成本即可冷启动）
         ↓
2. 训出 V1 版 Stage 1 (YOLO26n-pose) + Stage 2 (Tiny-CNN)
         ↓
3. 用自训练 V1 模型对剩余 review 帧（或新拍海康 016 暗场视频）做批量 AI 预标注
         ↓
4. 导入 X-AnyLabeling，人工仅快速修正漏检、飘点或 40°–65° 侧板
         ↓
5. 并入训练集 → 训出 V2 高泛化终极版模型
```

### 备选：使用本地 LabelMe 打开 `gold_review/labelme/`

```bash
# 1) 安装 labelme，锁定稳定版 PyQt5-Qt5==5.15.2，并移除冲突的 opencv-python
uv pip install --python .venv/bin/python labelme "PyQt5-Qt5==5.15.2" "PyQt5==5.15.11"
uv pip uninstall --python .venv/bin/python opencv-python
uv pip install --python .venv/bin/python --reinstall opencv-python-headless

# 2) 为 500 张 Gold 原图创建软链接（不占硬盘，方便目录翻页）
.venv/bin/python -c "
import json, os, glob
lm_dir = 'outputs/bootstrap_labels/gold_review/labelme'
for jf in glob.glob(f'{lm_dir}/*.json'):
    d = json.load(open(jf))
    src = os.path.abspath(os.path.join(lm_dir, d['imagePath']))
    dst = os.path.join(lm_dir, os.path.basename(src))
    if not os.path.exists(dst):
        os.symlink(src, dst)
print('软链接就绪！')
"

# 3) 启动 LabelMe（LabelMe 6+ 默认不存 Base64 原图）
.venv/bin/labelme outputs/bootstrap_labels/gold_review/labelme
```
