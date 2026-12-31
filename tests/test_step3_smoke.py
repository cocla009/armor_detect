# -*- coding: utf-8 -*-
"""Step 3 smoke tests: exporter, optical augmentation, Stage2Net, eval pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from armor_vision.augment import optical_aug as aug  # noqa: E402
from armor_vision.data import export_datasets as exp  # noqa: E402
from armor_vision.labels import IDENTITY_NAMES  # noqa: E402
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


# ---------------------------------------------------------------------------
# 1) Dataset exporter smoke test (Stage 1 e2 + Stage 2 48x48 ROI)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def exported_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_root = tmp_path_factory.mktemp("datasets_e2")
    cmd = [
        sys.executable, str(ROOT / "src/armor_vision/data/export_datasets.py"),
        "--annotations", str(ROOT / "outputs/bootstrap_labels/bootstrap_annotations.jsonl"),
        "--gold-labelme-dir", str(ROOT / "outputs/bootstrap_labels/gold_review/labelme"),
        "--keyframes-dir", str(ROOT / "outputs/keyframes"),
        "--out-dir", str(out_root),
        "--split", "video_holdout",
        "--mode", "stage1_agnostic",
        "--perturb-ratio", "0.5",
        "--neg-per-type", "1",
        "--seed", "42",
        "--workers", "8",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"export_datasets.py failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    return out_root


def test_export_stage1_and_stage2(exported_dataset: Path, tmp_path: Path) -> None:
    out_root = exported_dataset
    ds_dir = out_root / "stage1_stage1_agnostic_video_holdout"
    yaml_path = ds_dir / "dataset.yaml"
    assert yaml_path.is_file()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["kpt_shape"] == [4, 3]
    assert cfg["flip_idx"] == [1, 0, 3, 2]
    assert cfg["nc"] == 3
    assert [cfg["names"][i] for i in range(3)] == ["red", "blue", "grey_off"]
    manifest = json.loads((ds_dir / "stage1_export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["leakage_assertions"]["passed"] is True
    check_names = {c["name"] for c in manifest["leakage_assertions"]["checks"]}
    for req in ("split_file_frames_disjoint", "exported_frames_disjoint", "exported_frames_never_empty_negative"):
        assert req in check_names
    counts = manifest["counts_by_split"]
    total_frames = sum(counts[s]["frames"] for s in ("train", "val", "test"))
    total_instances = sum(counts[s]["instances"] for s in ("train", "val", "test"))
    # Stage 1 frame-level admission: only fully verified gold frames + clean silver frames are exported.
    # Works for both --only-gold (133 frames) and full 6000-frame bootstrap (1000+ frames).
    assert total_frames >= 133
    assert total_instances >= total_frames
    assert manifest["stage1_excluded_incomplete_frames"] >= 356
    assert manifest["leakage_assertions"]["checks"][-1]["name"] == "stage1_no_empty_label_files"
    # frame disjointness & non-empty labels & 17 tokens
    split_ids = {}
    for s in ("train", "val", "test"):
        label_files = sorted((ds_dir / "labels" / s).glob("*.txt"))
        img_files = sorted((ds_dir / "images" / s).iterdir())
        assert len(label_files) == counts[s]["frames"] == len(img_files)
        ids = {p.stem for p in label_files}
        split_ids[s] = ids
        for lf in label_files:
            txt = lf.read_text(encoding="utf-8").strip()
            assert txt, f"empty label file {lf}"
            for line in txt.splitlines():
                toks = line.split()
                assert len(toks) == 17
                assert int(toks[0]) in (0, 1, 2)  # agnostic color only
                vals = [float(x) for x in toks[1:]]
                assert all(0.0 <= v <= 1.0 for v in vals[:4])
                for k in range(4):
                    assert 0.0 <= vals[4 + 3 * k] <= 1.0 and 0.0 <= vals[4 + 3 * k + 1] <= 1.0
                    assert abs(vals[4 + 3 * k + 2] - 2.0) < 1e-9
    assert not (split_ids["train"] & split_ids["val"])
    assert not (split_ids["train"] & split_ids["test"])
    assert not (split_ids["val"] & split_ids["test"])
    # gold override & unverified exclusion stats
    assert manifest["counts_by_split"]["train"].get("source_gold", 0) > 0
    stage1_summary = json.loads((out_root / "export_summary.json").read_text(encoding="utf-8"))
    assert stage1_summary["merge_stats"]["unverified_shapes_skipped"] >= 300
    assert stage1_summary["merge_stats"]["skipped"].get("gold_no_valid_shapes_override_skip", 0) >= 1
    assert stage1_summary["merge_stats"]["stage1_eligible_frames"] == total_frames
    assert stage1_summary["merge_stats"]["stage1_ineligible_frames"] >= 356

    # ---- leakage assertion actually catches tampering ----
    meta = json.loads((ds_dir / "instance_meta.json").read_text(encoding="utf-8"))
    frames_meta = meta["frames"]
    split_obj, split_map = exp._load_split_obj(ROOT / "outputs/keyframes/splits", "video_holdout")
    manifest_map = exp.load_manifest_map(ROOT / "outputs/keyframes")
    exp.validate_split_file_and_assert_no_leakage(
        "video_holdout", split_obj, split_map, manifest_map, frames_meta
    )
    tampered = [dict(frames_meta[0], split="val" if frames_meta[0]["split"] != "val" else "train")] + frames_meta[1:]
    with pytest.raises(AssertionError):
        exp.validate_split_file_and_assert_no_leakage(
            "video_holdout", split_obj, split_map, manifest_map, tampered
        )

    # ---- Stage 2 manifest & ROI files ----
    s2_manifest_path = out_root / "stage2_manifest.jsonl"
    assert s2_manifest_path.is_file()
    s2_rows = [json.loads(l) for l in s2_manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(s2_rows) > 0
    required = {"identity", "color", "validity", "readability", "display", "orientation", "split",
                "roi_id", "image_path", "sample_kind", "is_perturbed", "perturb_type"}
    for r in s2_rows:
        assert required.issubset(r.keys())
        assert r["split"] in ("train", "val", "test")
        img_p = out_root / r["image_path"]
        assert img_p.is_file() and img_p.stat().st_size > 0
    kinds = {r["sample_kind"] for r in s2_rows}
    assert {"positive_gt", "positive_perturbed", "negative_bar", "negative_random", "negative_mirror_flipud"}.issubset(kinds)
    ptypes = {r["perturb_type"] for r in s2_rows if r["sample_kind"] == "positive_perturbed"}
    assert ptypes == {"edge_shift", "adjacent_pair_shift", "trapezoid"}
    # check ROI shapes and negative labels
    for r in s2_rows[:80]:
        im = cv2.imread(str(out_root / r["image_path"]), cv2.IMREAD_UNCHANGED)
        assert im is not None and im.shape == (48, 48, 3)
    for r in s2_rows:
        if r["sample_kind"].startswith("negative_"):
            assert r["validity"] == 0 and r["validity_name"] == "background"
        if r["sample_kind"] == "positive_gt":
            assert r["validity"] == 1 and not r["is_perturbed"] and r["perturb_type"] is None
    summary = json.loads((out_root / "stage2_export_summary.json").read_text(encoding="utf-8"))
    assert summary["roi_margin"] == 0.13
    assert summary["leakage_assertions"]["passed"] is True
    assert summary["total_rois"] == len(s2_rows)
    # spacing-aware margin check: expanded quad leaves ~13% border context (armor width ~74% of 48 px)
    # (verified structurally via expand_quad scale 1/(1-2*0.13))
    q = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float64)
    eq = exp.expand_quad(q, 0.13)
    assert np.isclose(eq[1, 0] - eq[0, 0], 100.0 / (1.0 - 0.26), rtol=1e-6)

    # ---- silver fallback merge (no gold labelme): only silver frames, zero empty negatives ----
    out2 = tmp_path / "datasets_silver_only"
    empty_gold = tmp_path / "no_gold_labelme"
    empty_gold.mkdir()
    cmd2 = [
        sys.executable, str(ROOT / "src/armor_vision/data/export_datasets.py"),
        "--annotations", str(ROOT / "outputs/bootstrap_labels/bootstrap_annotations.jsonl"),
        "--gold-labelme-dir", str(empty_gold),
        "--keyframes-dir", str(ROOT / "outputs/keyframes"),
        "--out-dir", str(out2),
        "--split", "video_holdout",
        "--mode", "stage1_agnostic",
        "--skip-stage2",
        "--workers", "2",
    ]
    res2 = subprocess.run(cmd2, cwd=str(ROOT), capture_output=True, text=True)
    assert res2.returncode == 0, res2.stderr
    s1_2 = json.loads((out2 / "export_summary.json").read_text(encoding="utf-8"))["stage1"]
    assert s1_2["leakage_assertions"]["passed"] is True
    silver_frames = sum(s1_2["counts_by_split"][s]["frames"] for s in ("train", "val", "test"))
    silver_inst = sum(s1_2["counts_by_split"][s]["instances"] for s in ("train", "val", "test"))
    assert silver_frames >= 133 and silver_inst >= silver_frames  # bootstrap silver tier only, no empty negatives
    for s in ("train", "val", "test"):
        assert s1_2["counts_by_split"][s].get("source_silver") == s1_2["counts_by_split"][s]["frames"]


def test_stage1_excludes_unverified_gold_frames(exported_dataset: Path) -> None:
    """Regression: frames with any unverified_bbox/ignore/review gold shape must never
    enter Stage 1 (detection) export, while Stage 2 may still use their valid single-plate
    instances (instance-level admission)."""
    gold_dir = ROOT / "outputs/bootstrap_labels/gold_review/labelme"
    unverified_frame_ids = set()
    incomplete_frame_ids = set()
    for p in sorted(gold_dir.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        fid = str(obj.get("frame_id") or p.stem)
        shapes = obj.get("shapes") or []
        obj_tier = obj.get("tier") if obj.get("tier") is not None else (obj.get("flags") or {}).get("frame_tier")
        frame_tier = str(obj_tier).lower() if obj_tier is not None else None
        shape_tiers = [
            str((sh.get("flags") or {}).get("tier", frame_tier or "review")).lower() for sh in shapes
        ]
        has_unverified = any(bool((sh.get("flags") or {}).get("unverified_bbox", False)) for sh in shapes)
        has_ignore = any(t == "ignore" for t in shape_tiers)
        has_review = any(t == "review" for t in shape_tiers)
        if has_unverified or has_ignore:
            unverified_frame_ids.add(fid)
        if has_unverified or has_ignore or has_review or (frame_tier is not None and frame_tier != "silver"):
            incomplete_frame_ids.add(fid)
    assert len(unverified_frame_ids) == 329  # frames containing unverified_bbox / tier ignore shapes
    assert len(incomplete_frame_ids) == 367  # blocks all 356 review frames + 11 ignore frames

    ds_dir = exported_dataset / "stage1_stage1_agnostic_video_holdout"
    meta = json.loads((ds_dir / "instance_meta.json").read_text(encoding="utf-8"))
    exported_ids = {str(fr["frame_id"]) for fr in meta["frames"]}
    assert len(exported_ids) == len(meta["frames"]) >= 133
    assert exported_ids.isdisjoint(unverified_frame_ids), (
        f"unverified frames leaked into Stage 1: {sorted(exported_ids & unverified_frame_ids)[:5]}"
    )
    assert exported_ids.isdisjoint(incomplete_frame_ids), (
        f"incomplete gold frames leaked into Stage 1: {sorted(exported_ids & incomplete_frame_ids)[:5]}"
    )
    # every exported label file belongs to an admitted frame and is non-empty
    for s in ("train", "val", "test"):
        label_ids = {p.stem for p in (ds_dir / "labels" / s).glob("*.txt")}
        assert label_ids <= exported_ids
        assert all(label_ids)
    # Stage 2 (ROI classification) allows valid single-plate instances from those frames
    s2_rows = [
        json.loads(l) for l in (exported_dataset / "stage2_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    s2_frame_ids = {str(r["frame_id"]) for r in s2_rows}
    assert s2_frame_ids & unverified_frame_ids, "Stage 2 should still use geometrically valid ROIs from partially verified frames"
    assert len(s2_frame_ids) >= 489  # includes gold frames + full silver frames with valid plates


# ---------------------------------------------------------------------------
# 2) Optical augmentation unit tests
# ---------------------------------------------------------------------------

def test_flip_horizontal_keypoint_permutation() -> None:
    img = np.zeros((80, 120, 3), dtype=np.uint8)
    kpts = np.array([[20, 15], [100, 18], [102, 65], [18, 62]], dtype=np.float64)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    for (x, y), c in zip(kpts, colors):
        cv2.rectangle(img, (int(x) - 2, int(y) - 2), (int(x) + 2, int(y) + 2), c, -1)
    out, kp2 = aug.flip_horizontal(img, kpts)
    H, W = img.shape[:2]
    perm = [1, 0, 3, 2]
    expected = kpts[perm].copy()
    expected[:, 0] = (W - 1) - expected[:, 0]
    assert np.allclose(kp2, expected, atol=1e-9)
    # mirrored pixel colours match transformed keypoints
    for i in range(4):
        x, y = int(round(kp2[i, 0])), int(round(kp2[i, 1]))
        assert np.array_equal(out[y, x], img[y, W - 1 - x])
        # color at new point equals color of original permuted point mirrored
        ox, oy = int(round(kpts[perm[i], 0])), int(round(kpts[perm[i], 1]))
        assert np.array_equal(out[y, x], img[oy, ox])


def test_simulate_6mm_scale_barrel_keypoint_alignment() -> None:
    H, W = 180, 240
    kpts = np.array([[60, 40], [180, 40], [180, 140], [60, 140]], dtype=np.float64)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img_f = np.zeros((H, W, 3), dtype=np.float32)
    for x, y in kpts:
        blob = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.2 ** 2))
        for c in range(3):
            img_f[:, :, c] = np.maximum(img_f[:, :, c], blob * 255.0)
    img = np.clip(np.rint(img_f), 0, 255).astype(np.uint8)

    target_w = 40.0
    k1 = -0.25
    out, kp_out, meta = aug.simulate_6mm_view(img, kpts, target_width_px=target_w, k1=k1)
    assert meta["k1"] == k1
    # analytic expected transformation: resize pixel-center mapping -> barrel forward model
    s = target_w / 120.0
    exp_s = (kpts + 0.5) * s - 0.5
    c = ((out.shape[1] - 1) / 2.0, (out.shape[0] - 1) / 2.0)
    R = meta["barrel_norm_radius"]
    d = exp_s - np.array(c)
    r_u = np.linalg.norm(d, axis=1) / R
    exp_d = np.array(c) + d * (1.0 + k1 * r_u ** 2)[:, None]
    assert np.allclose(kp_out, exp_d, atol=1e-6), f"keypoint/model mismatch: {kp_out} vs {exp_d}"
    # image content must align with transformed keypoints (blob local maxima within 1.5 px)
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for k in range(4):
        x, y = float(kp_out[k, 0]), float(kp_out[k, 1])
        xi, yi = int(round(x)), int(round(y))
        win = gray[max(0, yi - 2):yi + 3, max(0, xi - 2):xi + 3]
        my, mx = np.unravel_index(int(np.argmax(win)), win.shape)
        lx = max(0, xi - 2) + mx
        ly = max(0, yi - 2) + my
        assert np.hypot(lx - x, ly - y) <= 1.5, f"blob not aligned at kpt {k}: ({x},{y}) vs ({lx},{ly})"
        assert float(gray[yi, xi]) > 60.0
    # out-of-range checks
    with pytest.raises(ValueError):
        aug.simulate_6mm_view(img, kpts, target_width_px=8.0, k1=-0.2)
    with pytest.raises(ValueError):
        aug.apply_barrel_distortion(img, kpts, k1=0.1)


def test_linear_light_pwm_and_motion_blur() -> None:
    H, W = 48, 64
    img = np.full((H, W, 3), 180, dtype=np.uint8)
    kpts = np.array([[8, 8], [55, 8], [55, 40], [8, 40]], dtype=np.float64)
    out, kp2, meta = aug.apply_pwm_scan_bands(
        img, kpts, num_bands=3, alpha_range=(0.4, 0.4), dropout_prob=0.0, seed=7
    )
    assert out.dtype == np.uint8 and out.shape == img.shape and np.allclose(kp2, kpts)
    assert np.isfinite(out.astype(np.float64)).all()
    assert out.min() >= 0 and out.max() <= 255
    assert len(meta["bands"]) == 3
    lin_in = aug.srgb_to_linear(img)
    lin_out = aug.srgb_to_linear(out)
    for band in meta["bands"]:
        assert band["kind"] == "attenuate" and abs(band["linear_factor"] - 0.6) < 1e-6
        y0, y1, x0, x1 = band["y0"], band["y1"], band["x0"], band["x1"]
        ratio = float(np.median(lin_out[y0:y1, x0:x1 + 1] / np.maximum(lin_in[y0:y1, x0:x1 + 1], 1e-6)))
        assert abs(ratio - 0.6) < 0.03, f"PWM attenuation not applied in linear light: ratio={ratio}"
    # dropout variant
    out_d, _, meta_d = aug.apply_pwm_scan_bands(
        img, kpts, num_bands=2, alpha_range=(0.4, 0.4), dropout_prob=1.0, seed=3
    )
    assert all(b["kind"] == "dropout" and b["linear_factor"] == 0.0 for b in meta_d["bands"])
    for band in meta_d["bands"]:
        by0, by1, bx0, bx1 = band["y0"], band["y1"], band["x0"], band["x1"]
        assert out_d[by0:by1, bx0:bx1 + 1].max() == 0
    # motion blur (linear light) sanity: no NaN / out of bounds / shape preserved
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    blurred, kp3 = aug.apply_motion_blur(noisy, kpts, length=9, angle_deg=30.0)
    assert blurred.dtype == np.uint8 and blurred.shape == noisy.shape and np.allclose(kp3, kpts)
    assert np.isfinite(blurred.astype(np.float64)).all()
    kernel = aug.make_motion_blur_kernel(9, 30.0)
    assert abs(float(kernel.sum()) - 1.0) < 1e-5
    # convolution is energy-preserving in LINEAR light (display-space mean shifts due to gamma)
    lin_mean_in = float(aug.srgb_to_linear(noisy).mean())
    lin_mean_out = float(aug.srgb_to_linear(blurred).mean())
    assert abs(lin_mean_out - lin_mean_in) < 0.05, f"linear-light mean changed: {lin_mean_in} -> {lin_mean_out}"
    with pytest.raises(ValueError):
        aug.apply_motion_blur(noisy, kpts, length=40)
    # low-exposure / overexposure linear-light regimes produce valid images
    low, _ = aug.apply_low_exposure(noisy, kpts, gamma=2.2, gain=0.6)
    over, _ = aug.apply_overexposure_halo(noisy, kpts, gain=3.0, bloom_sigma=2.5)
    for im in (low, over):
        assert im.dtype == np.uint8 and im.shape == noisy.shape
        assert np.isfinite(im.astype(np.float64)).all() and im.min() >= 0 and im.max() <= 255
    # stage red-line guards
    with pytest.raises(ValueError):
        aug.rotate_small_angle(img, kpts, 90.0)
    with pytest.raises(ValueError):
        aug.augment_stage2_roi(np.zeros((48, 48, 3), np.uint8), seed=0, hsv_h=0.05)


def test_stage1_composite_aug_sync() -> None:
    img = np.full((120, 160, 3), 100, dtype=np.uint8)
    kpts = np.array([[40, 30], [120, 30], [120, 90], [40, 90]], dtype=np.float64)
    out, kp, meta = aug.augment_stage1(img, kpts, seed=123, fliplr_prob=1.0,
                                       cross_focal_prob=0.0, exposure_prob=0.0,
                                       motion_blur_prob=0.0, pwm_prob=0.0, degrees=0.0)
    assert meta.get("fliplr") is True and meta.get("kpt_flip_perm") == [1, 0, 3, 2]
    assert np.allclose(kp, [[159 - 120, 30], [159 - 40, 30], [159 - 40, 90], [159 - 120, 90]])


# ---------------------------------------------------------------------------
# 3) Stage2Net param count / forward / loss backward / ONNX export
# ---------------------------------------------------------------------------

def test_stage2_net_and_loss_and_onnx(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = Stage2Net()
    n_params = count_parameters(model)
    assert PARAM_COUNT_MIN <= n_params <= PARAM_COUNT_MAX, f"params={n_params} outside [50K,150K]"
    x = torch.randn(2, 3, 48, 48)
    out = model(x)
    assert set(out.keys()) == set(HEAD_NAMES)
    for name, logits in out.items():
        assert logits.shape == (2, HEAD_NUM_CLASSES[name])
    # loss masking test
    loss_fn = Stage2Loss()
    B = 4
    targets = {
        "identity": torch.tensor([0, 2, 3, 5]),
        "color": torch.tensor([0, 1, 0, 1]),
        "validity": torch.tensor([1, 0, 1, 1]),
        "readability": torch.tensor([1, 1, 0, 1]),
        "display": torch.zeros(B, dtype=torch.long),
        "orientation": torch.zeros(B, dtype=torch.long),
    }
    logits = model(torch.randn(B, 3, 48, 48))
    losses1 = loss_fn(logits, targets)
    # only sample 0 and 3 have validity==armor & readability==readable
    assert loss_fn.last_mask_count == 2
    # mutate identity labels on masked-out samples (idx 1 background, idx 2 unreadable): identity loss unchanged
    targets_masked_changed = dict(targets)
    targets_masked_changed["identity"] = targets["identity"].clone()
    targets_masked_changed["identity"][1] = 8
    targets_masked_changed["identity"][2] = 8
    losses2 = loss_fn(logits, targets_masked_changed)
    assert torch.allclose(losses1["identity"], losses2["identity"], atol=1e-7)
    # mutate identity on a valid readable armor sample: identity loss must change
    targets_valid_changed = dict(targets)
    targets_valid_changed["identity"] = targets["identity"].clone()
    targets_valid_changed["identity"][0] = 4
    losses3 = loss_fn(logits, targets_valid_changed)
    assert not torch.allclose(losses1["identity"], losses3["identity"], atol=1e-7)
    # backward gradients finite
    model.zero_grad(set_to_none=True)
    losses1["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    # static batch [8,3,48,48] ONNX export + verify shapes
    onnx_path = tmp_path / "stage2_b8.onnx"
    info = export_stage2_onnx(model, onnx_path, batch_size=8, opset=13, verify_runtime=True)
    assert onnx_path.is_file() and onnx_path.stat().st_size > 0
    assert info["input_shape"] == [8, 3, 48, 48]
    assert info["params"] == n_params
    for name in HEAD_NAMES:
        assert info["torch_output_shapes"][name] == [8, HEAD_NUM_CLASSES[name]]
    assert info.get("onnx_checker") == "passed"
    if "onnxruntime_output_shapes" in info:
        for name in HEAD_NAMES:
            assert info["onnxruntime_output_shapes"][name] == [8, HEAD_NUM_CLASSES[name]]


def test_stage2_loss_pure_negative_batch_masks_attribute_heads() -> None:
    """Regression: on an all-background (validity==0) batch, identity/color/readability/
    display/orientation losses and gradients must be exact zero; only validity is trained."""
    torch.manual_seed(0)
    model = Stage2Net()
    model.train()
    loss_fn = Stage2Loss()
    B = 4
    x = torch.randn(B, 3, 48, 48)
    # Deliberately non-background-looking targets on negative rows: masking must ignore them.
    targets = {
        "identity": torch.tensor([0, 1, 2, 3], dtype=torch.long),
        "color": torch.tensor([0, 1, 0, 1], dtype=torch.long),
        "validity": torch.zeros(B, dtype=torch.long),
        "readability": torch.tensor([1, 1, 0, 0], dtype=torch.long),
        "display": torch.tensor([0, 1, 2, 3], dtype=torch.long),
        "orientation": torch.tensor([0, 1, 2, 3], dtype=torch.long),
    }
    logits = model(x)
    for v in logits.values():
        v.retain_grad()
    losses = loss_fn(logits, targets)
    assert loss_fn.last_mask_count == 0
    for name in ("identity", "color", "readability", "display", "orientation"):
        assert float(losses[name].detach().item()) == 0.0, f"{name} loss should be 0 on pure negatives"
    assert float(losses["validity"].detach().item()) > 0.0
    model.zero_grad(set_to_none=True)
    losses["total"].backward()
    for name in ("identity", "color", "readability", "display", "orientation"):
        grad = logits[name].grad
        assert grad is not None and float(grad.abs().sum().item()) == 0.0, f"{name} logits gradient must be 0"
        wgrad = model.heads[name].weight.grad
        assert wgrad is None or float(wgrad.abs().sum().item()) == 0.0, f"{name} head weight gradient must be 0"
    vgrad = logits["validity"].grad
    assert vgrad is not None and float(vgrad.abs().sum().item()) > 0.0
    vwgrad = model.heads["validity"].weight.grad
    assert vwgrad is not None and float(vwgrad.abs().sum().item()) > 0.0
    assert torch.allclose(
        losses["total"].detach(), losses["validity"].detach() * float(loss_fn.weights["validity"]), atol=1e-7
    )


# ---------------------------------------------------------------------------
# 4) Eval pipeline: synthetic perturbation tests
# ---------------------------------------------------------------------------

def _rect_quad(cx: float, cy: float, w: float, h: float) -> list:
    return [
        [cx - w / 2.0, cy - h / 2.0],
        [cx + w / 2.0, cy - h / 2.0],
        [cx + w / 2.0, cy + h / 2.0],
        [cx - w / 2.0, cy + h / 2.0],
    ]


def _shift_quad(q: list, dx: float, dy: float) -> list:
    return [[p[0] + dx, p[1] + dy] for p in q]


def _frame_pred(fid: str, preds: list) -> dict:
    return {"frame_id": fid, "instances": preds}


def _inst(quad: list, identity: str = "d1", color: str = "red", readability: str = "readable",
          validity: str = "armor") -> dict:
    return {"quad_px": quad, "identity": identity, "color": color, "readability": readability,
            "validity": validity, "display": "normal", "orientation": "0deg"}


def _run_eval(tmp_path: Path, gt_obj: dict, pred_obj: dict, name: str,
              gt_samples: Path | None = None, pred_samples: Path | None = None) -> dict:
    gt_path = tmp_path / f"{name}_gt.json"
    pred_path = tmp_path / f"{name}_pred.json"
    gt_path.write_text(json.dumps(gt_obj), encoding="utf-8")
    pred_path.write_text(json.dumps(pred_obj), encoding="utf-8")
    out_dir = tmp_path / f"{name}_out"
    cmd = [
        sys.executable, str(ROOT / "tools/eval_pipeline.py"),
        "--gt", str(gt_path), "--pred", str(pred_path),
        "--out-dir", str(out_dir), "--name", name,
        "--latency-iters", "6", "--latency-warmup", "2",
    ]
    if gt_samples is not None:
        cmd += ["--gt-samples", str(gt_samples)]
    if pred_samples is not None:
        cmd += ["--pred-samples", str(pred_samples)]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"eval_pipeline failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    assert (out_dir / "eval_report.json").is_file()
    assert (out_dir / "eval_report.md").is_file()
    md = (out_dir / "eval_report.md").read_text(encoding="utf-8")
    assert "MPE" in md and "关键点排列" in md and "端到端推理延迟" in md
    return json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))


def test_eval_pipeline_clean_localization_and_metrics(tmp_path: Path) -> None:
    frames_gt, frames_pred = [], []
    # f1: w=20 (<30), frontal, +0.5px x shift, identity/color correct
    q1 = _rect_quad(100, 100, 20, 20)
    frames_gt.append({"frame_id": "f1", "width": 1000, "height": 1000, "split": "test",
                      "instances": [dict(_inst(q1, "d1", "red"), color="red", identity="d1")]})
    frames_pred.append(_frame_pred("f1", [_inst(_shift_quad(q1, 0.5, 0.0), "d1", "red")]))
    # f2: w=45 h=90 side-view aspect 0.5, exact quad, wrong digit & wrong color
    q2 = _rect_quad(300, 300, 45, 90)
    frames_gt.append({"frame_id": "f2", "width": 1000, "height": 1000, "split": "test",
                      "instances": [_inst(q2, "d3", "blue")]})
    frames_pred.append(_frame_pred("f2", [_inst(q2, "d7", "red")]))
    # f3: w=80 h=80 frontal, +2px x shift, identity correct; pred unreadable
    q3 = _rect_quad(500, 500, 80, 80)
    frames_gt.append({"frame_id": "f3", "width": 1000, "height": 1000, "split": "test",
                      "instances": [_inst(q3, "d4", "red", "readable")]})
    frames_pred.append(_frame_pred("f3", [_inst(_shift_quad(q3, 2.0, 0.0), "d4", "red", "unreadable")]))
    # f4: w=150 h=100 (>100) frontal, exact quad, correct
    q4 = _rect_quad(800, 400, 150, 100)
    frames_gt.append({"frame_id": "f4", "width": 1000, "height": 1000, "split": "test",
                      "instances": [_inst(q4, "d7", "blue")]})
    frames_pred.append(_frame_pred("f4", [_inst(q4, "d7", "blue")]))

    # GT instance fields need gt_color/gt_readability normalized by loader; color strings accepted
    report = _run_eval(tmp_path, {"frames": frames_gt}, {"frames": frames_pred}, "clean")
    loc = report["localization"]
    assert loc["matched_pairs"] == 4
    assert abs(loc["mpe_px"] - 0.625) < 1e-4
    assert abs(loc["pck_at_1px"] - 0.75) < 1e-6
    assert abs(loc["pck_at_2px"] - 1.0) < 1e-6
    assert loc["ae_percentiles_px"]["p50"] == pytest.approx(0.25, abs=1e-4)
    assert loc["ae_percentiles_px"]["p90"] == pytest.approx(2.0, abs=1e-4)
    assert loc["edge_bias_px"]["right"] == pytest.approx(0.625, abs=1e-4)
    assert loc["edge_bias_px"]["left"] == pytest.approx(-0.625, abs=1e-4)
    assert loc["edge_bias_px"]["top"] == pytest.approx(0.0, abs=1e-4)
    assert loc["edge_bias_px"]["bottom"] == pytest.approx(0.0, abs=1e-4)
    assert abs(loc["mpe_by_width_bucket"]["<30"] - 0.5) < 1e-4
    assert abs(loc["mpe_by_width_bucket"]["30-60"] - 0.0) < 1e-4
    assert abs(loc["mpe_by_width_bucket"]["60-100"] - 2.0) < 1e-4
    assert abs(loc["mpe_by_width_bucket"][">100"] - 0.0) < 1e-4
    assert abs(loc["mpe_by_aspect"]["side_lt_0.65"] - 0.0) < 1e-4
    assert abs(loc["mpe_by_aspect"]["frontal_ge_0.65"] - (10.0 / 12.0)) < 1e-4
    order = report["keypoint_order"]
    assert order["keypoint_permutation_error_rate"] == 0.0
    assert order["winding_error_rate"] == 0.0
    assert order["zero_error_target_passed"] is True
    rec = report["stratified_recall"]
    assert rec["overall"]["recall"] == 1.0
    sem = report["semantic"]
    # identities GT [d1,d3,d4,d7] vs pred [d1,d7,d4,d7]
    assert sem["digit_macro_f1"] == pytest.approx((1.0 + 0.0 + 1.0 + 2.0 / 3.0) / 4.0, abs=1e-3)
    assert sem["color_error_rate"] == pytest.approx(0.25, abs=1e-4)
    # latency numeric
    lat = report["latency"]
    for k in ("p50", "p95", "p99"):
        assert lat["e2e_ms"][k] is not None and lat["e2e_ms"][k] >= 0.0
        assert lat["latency_ms"][k] is not None


def test_eval_pipeline_full_dual_permutation_winding_stratified(tmp_path: Path) -> None:
    frames_gt, frames_pred = [], []
    specs = [
        ("f1", 20, 20), ("f2", 45, 90), ("f3", 80, 80),
    ]
    for idx, (fid, w, h) in enumerate(specs):
        q = _rect_quad(100 + idx * 200, 200, w, h)
        frames_gt.append({"frame_id": fid, "width": 1000, "height": 1000, "split": "test",
                          "instances": [_inst(q, "d1", "red")]})
        frames_pred.append(_frame_pred(fid, [_inst(q, "d1", "red")]))
    # f4: 90-deg cyclic permutation (width 150 -> >100 bucket)
    q4 = _rect_quad(800, 200, 150, 75)
    frames_gt.append({"frame_id": "f4", "width": 1000, "height": 1000, "split": "test",
                      "instances": [_inst(q4, "d3", "blue")]})
    perm_q4 = [q4[1], q4[2], q4[3], q4[0]]
    frames_pred.append(_frame_pred("f4", [_inst(perm_q4, "d3", "blue")]))
    # f5: reversed winding (width 120)
    q5 = _rect_quad(800, 400, 120, 80)
    frames_gt.append({"frame_id": "f5", "width": 1000, "height": 1000, "split": "test",
                      "instances": [_inst(q5, "d4", "red")]})
    rev_q5 = [q5[0], q5[3], q5[2], q5[1]]
    frames_pred.append(_frame_pred("f5", [_inst(rev_q5, "d4", "red")]))
    # f6: dual-plate frame, both recalled
    q6a = _rect_quad(200, 600, 70, 70)
    q6b = _rect_quad(360, 600, 90, 80)
    frames_gt.append({"frame_id": "f6", "width": 1000, "height": 1000, "split": "test",
                      "instances": [_inst(q6a, "d1", "red"), _inst(q6b, "d3", "red")]})
    frames_pred.append(_frame_pred("f6", [_inst(q6a, "d1", "red"), _inst(q6b, "d3", "red")]))
    # f7: dual-plate frame, only first recalled (second width 110 >100 missed)
    q7a = _rect_quad(600, 600, 60, 60)
    q7b = _rect_quad(800, 600, 110, 60)
    frames_gt.append({"frame_id": "f7", "width": 1000, "height": 1000, "split": "test",
                      "instances": [_inst(q7a, "d4", "blue"), _inst(q7b, "d7", "blue")]})
    frames_pred.append(_frame_pred("f7", [_inst(q7a, "d4", "blue")]))

    report = _run_eval(tmp_path, {"frames": frames_gt}, {"frames": frames_pred}, "full")
    counts = report["counts"]
    assert counts["gt_instances"] == 9
    assert counts["matched_instances"] == 8
    assert counts["unmatched_gt_instances"] == 1
    assert counts["unmatched_pred_instances"] == 0
    rec = report["stratified_recall"]
    assert rec["overall"]["recall"] == pytest.approx(8 / 9, abs=1e-4)
    byw = rec["by_width_bucket"]
    assert byw["<30"]["gt"] == 1 and byw["<30"]["recall"] == 1.0
    assert byw["30-60"]["gt"] == 1 and byw["30-60"]["recall"] == 1.0
    assert byw["60-100"]["gt"] == 4 and byw["60-100"]["recall"] == 1.0
    assert byw[">100"]["gt"] == 3 and byw[">100"]["matched"] == 2
    assert byw[">100"]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert rec["by_aspect"]["side_lt_0.65"]["gt"] == 1
    assert rec["by_aspect"]["side_lt_0.65"]["recall"] == 1.0
    assert rec["by_aspect"]["frontal_ge_0.65"]["gt"] == 8
    assert rec["by_aspect"]["frontal_ge_0.65"]["recall"] == pytest.approx(7 / 8, abs=1e-4)
    dp = rec["dual_plate"]
    assert dp["frames"] == 2 and dp["all_recalled_frames"] == 1
    assert dp["simultaneous_recall"] == pytest.approx(0.5, abs=1e-6)
    assert dp["instance_recall"] == pytest.approx(0.75, abs=1e-6)
    order = report["keypoint_order"]
    assert order["permutation_errors"] == 1
    assert order["winding_errors"] == 1
    assert order["pred_instances_evaluated"] == 8
    assert order["matched_pairs_checked"] == 7  # f5 winding-invalid excluded from shift check
    assert order["keypoint_permutation_error_rate"] == pytest.approx(1 / 7, abs=1e-4)
    assert order["winding_error_rate"] == pytest.approx(1 / 8, abs=1e-4)
    assert order["permutation_or_winding_error_rate"] == pytest.approx(2 / 8, abs=1e-4)
    assert order["zero_error_target_passed"] is False
    # exact MPE from known synthetic errors (only f4 cyclic + f5 reversed contribute)
    all_errs = []
    for gt_q, pr_q in (
        (_rect_quad(800, 200, 150, 75), perm_q4),
        (_rect_quad(800, 400, 120, 80), rev_q5),
    ):
        g = np.asarray(gt_q, float)
        p = np.asarray(pr_q, float)
        all_errs.extend([float(np.linalg.norm(p[k] - g[k])) for k in range(4)])
    expected_mpe = float(np.sum(all_errs)) / (8 * 4)  # 8 matched pairs * 4 keypoints
    expected_mpe_gt100 = float(np.mean(all_errs))  # f4 & f5 are the only >100px matched pairs
    loc = report["localization"]
    assert loc["mpe_px"] == pytest.approx(expected_mpe, abs=1e-3)
    assert loc["mpe_by_width_bucket"][">100"] == pytest.approx(expected_mpe_gt100, abs=1e-3)
    assert loc["mpe_dual_plate"] == pytest.approx(0.0, abs=1e-6)
    assert loc["mpe_by_width_bucket"]["60-100"] == pytest.approx(0.0, abs=1e-6)
    lat = report["latency"]
    assert lat["e2e_ms"]["p50"] > 0 and lat["e2e_ms"]["p95"] >= lat["e2e_ms"]["p50"] - 1e-9


def test_eval_pipeline_semantic_samples(tmp_path: Path) -> None:
    samples_gt = [
        {"roi_id": "s1", "split": "test", "validity": 1, "readability": 1, "identity": 0, "identity_name": "d1", "color": 0, "color_name": "red"},
        {"roi_id": "s2", "split": "test", "validity": 1, "readability": 1, "identity": 2, "identity_name": "d3", "color": 1, "color_name": "blue"},
        {"roi_id": "s3", "split": "test", "validity": 1, "readability": 1, "identity": 8, "identity_name": "unknown", "color": 0, "color_name": "red"},
        {"roi_id": "s4", "split": "test", "validity": 1, "readability": 0, "identity": 8, "identity_name": "unknown", "color": 0, "color_name": "red"},
        {"roi_id": "b1", "split": "test", "validity": 0, "readability": 0, "identity": 8, "identity_name": "unknown", "color": 2, "color_name": "grey_off"},
        {"roi_id": "b2", "split": "test", "validity": 0, "readability": 0, "identity": 8, "identity_name": "unknown", "color": 2, "color_name": "grey_off"},
    ]
    gt_samples_path = tmp_path / "samples_gt.jsonl"
    gt_samples_path.write_text("".join(json.dumps(r) + "\n" for r in samples_gt), encoding="utf-8")
    samples_pred = [
        {"roi_id": "s1", "validity": "armor", "readability": "readable", "identity": "d1", "color": "red"},
        {"roi_id": "s2", "validity": "armor", "readability": "readable", "identity": "d7", "color": "red"},
        {"roi_id": "s3", "validity": "armor", "readability": "readable", "identity": "d5", "color": "red"},
        {"roi_id": "s4", "validity": "armor", "readability": "unreadable", "identity": "unknown", "color": "red"},
        {"roi_id": "b1", "validity": "armor", "readability": "unreadable", "identity": "unknown", "color": "grey_off"},
        {"roi_id": "b2", "validity": "background", "readability": "unreadable", "identity": "unknown", "color": "grey_off"},
    ]
    report = _run_eval(
        tmp_path,
        {"frames": []},
        {"frames": [], "samples": samples_pred},
        "samples",
        gt_samples=gt_samples_path,
    )
    sem = report["semantic"]
    assert sem["counts"]["armor_items"] == 4
    assert sem["counts"]["background_items"] == 2
    assert sem["counts"]["unknown_armor_items"] == 2
    # digit macro F1 on GT readable s1(d1),s2(d3),s3(unknown) vs pred d1,d7,d5 -> only d1 correct
    assert sem["digit_macro_f1"] == pytest.approx(1 / 3, abs=1e-4)
    assert sem["digit_accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    assert sem["color_error_rate"] == pytest.approx(0.25, abs=1e-4)
    assert sem["background_false_acceptance_rate"] == pytest.approx(0.5, abs=1e-4)
    assert sem["unknown_false_acceptance_rate"] == pytest.approx(0.5, abs=1e-4)
    assert sem["unknown_or_background_false_acceptance_rate"] == pytest.approx(0.5, abs=1e-4)
    assert sem["readability_rejection_coverage"] == pytest.approx(1.0, abs=1e-4)
    assert sem["readability_accepted_accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    assert sem["readability_accept_coverage"] == pytest.approx(1.0, abs=1e-4)
