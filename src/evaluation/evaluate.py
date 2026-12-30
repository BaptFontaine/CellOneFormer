"""
Comprehensive benchmark evaluation script for CellOneFormer.

Features:
- Evaluates one or multiple checkpoints on an annotated folder (e.g. DatasetCellSeg/tuning).
- Computes official NeurIPS CellSeg & panoptic metrics:
  F1@0.5, Precision@0.5, Recall@0.5, PQ@0.5 (SQ * RQ), AP@50, AP@75, mAP@[50:95],
  splits (over-segmentation), merges (under-segmentation), counting MAE, and runtime.
- Stratifies metrics by microscopy modality (if detectable or provided via CSV) and by cell density.
- Optional fast score-threshold sweep (caches GPU tile inference once) for Precision-Recall calibration.
- Saves per_image_metrics.csv, evaluation_report.json, evaluation_report.md, and TP/FP/FN error maps.
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.tiler import SlidingWindowTiler, load_instance_mask, load_microscopy_image
from src.inference.predict import infer_tiles_batched, load_trained_model, predict_full_image
from src.inference.stitcher import TileStitcher
from src.training.train import find_image_mask_pairs
from src.utils.metrics import (
    compute_challenge_benchmark_metrics_from_labels,
    create_error_overlay,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CellOneFormer checkpoints on an annotated microscopy dataset")
    parser.add_argument("--input-dir", type=str, required=True, help="Folder containing images/ and labels/ (or flat pairs)")
    parser.add_argument(
        "--weights",
        type=str,
        nargs="+",
        required=True,
        help="One or more checkpoint paths (.pt) to evaluate and compare",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--output-dir", type=str, default="predictions/evaluation", help="Directory for reports and error maps")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--score-threshold", type=float, default=None, help="Override confidence threshold")
    parser.add_argument("--stitch-iou", type=float, default=None, help="Override Soft-IoU stitch threshold")
    parser.add_argument("--min-area", type=int, default=None, help="Override minimum cell area (px)")
    parser.add_argument("--max-area", type=int, default=None, help="Override maximum cell area (px)")
    parser.add_argument("--tta", action="store_true", help="Enable Test-Time Augmentation")
    parser.add_argument("--multiscale", action="store_true", help="Enable 0.5x + 1.0x multi-scale inference")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on evaluated images")
    parser.add_argument(
        "--modality-csv",
        type=str,
        default=None,
        help="Optional CSV mapping image filename/stem to modality (columns: image,modality)",
    )
    parser.add_argument(
        "--sweep-thresholds",
        type=str,
        default=None,
        help="Comma-separated score thresholds to sweep (e.g. '0.15,0.2,0.25,0.3,0.4,0.5')",
    )
    parser.add_argument(
        "--save-error-maps",
        type=int,
        default=10,
        help="Save Green(TP)/Red(FP)/Blue(FN) error overlays for the N worst images (-1 for all, 0 to disable)",
    )
    return parser.parse_args()


def load_modality_map(csv_path: Optional[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not csv_path or not os.path.exists(csv_path):
        return mapping
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_key = (row.get("image") or row.get("filename") or row.get("name") or "").strip()
            mod = (row.get("modality") or "").strip().lower()
            if img_key and mod:
                mapping[img_key] = mod
                mapping[Path(img_key).stem] = mod
    return mapping


def infer_modality(img_path: Path, modality_map: Dict[str, str]) -> str:
    if img_path.name in modality_map:
        return modality_map[img_path.name]
    if img_path.stem in modality_map:
        return modality_map[img_path.stem]
    lower = str(img_path).lower()
    for mod, keywords in [
        ("brightfield", ("brightfield", "bf_", "_bf", "wholecell", "he_", "histology")),
        ("fluorescence", ("fluor", "fluo", "dapi", "gfp", "rfp", "hoechst")),
        ("phase_contrast", ("phase", "pc_", "_pc", "pcm")),
        ("dic", ("dic_", "_dic", "differential")),
    ]:
        if any(kw in lower for kw in keywords):
            return mod
    return "unknown"


def density_bucket(gt_count: int) -> str:
    if gt_count < 50:
        return "low (<50)"
    if gt_count <= 200:
        return "medium (50-200)"
    return "high (>200)"


def aggregate_rows(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = [
        "F1_50", "Precision_50", "Recall_50", "PQ_50", "SQ_50",
        "AP_50", "AP_75", "mAP_50_95", "mean_f1", "count_abs_err", "runtime_s",
    ]
    agg: Dict[str, float] = {"num_images": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r]
        agg[k] = round(float(np.mean(vals)), 4) if vals else 0.0
    agg["total_TP_50"] = int(sum(r.get("TP_50", 0) for r in rows))
    agg["total_FP_50"] = int(sum(r.get("FP_50", 0) for r in rows))
    agg["total_FN_50"] = int(sum(r.get("FN_50", 0) for r in rows))
    agg["total_splits"] = int(sum(r.get("splits", 0) for r in rows))
    agg["total_merges"] = int(sum(r.get("merges", 0) for r in rows))
    return agg


def run_threshold_sweep(
    annotated_pairs: List[Tuple[Path, Path]],
    model_module,
    cfg: Dict[str, Any],
    device: torch.device,
    thresholds: List[float],
    stitch_iou: float,
    min_area: int,
    max_area: int,
) -> List[Dict[str, Any]]:
    """Caches tile predictions once at min(thresholds) and sweeps score_threshold rapidly."""
    percentile_norm = cfg["data"].get("percentile_norm", True)
    apply_clahe = cfg["data"].get("apply_clahe", False)
    tile_size = int(cfg["inference"].get("tile_size", 512))
    tile_overlap = int(cfg["inference"].get("tile_overlap", 96))
    batch_size = int(cfg["inference"].get("batch_size", 4))
    gaussian_seam = bool(cfg["inference"].get("gaussian_seam_weighting", True))
    task_name = cfg["model"].get("task", "instance").lower()
    task_key = "instance" if "instance" in task_name else ("semantic" if "semantic" in task_name else "panoptic")

    tiler = SlidingWindowTiler(tile_size=tile_size, tile_overlap=tile_overlap, min_cell_area=min_area)
    min_thr = min(thresholds)
    cached = []

    for img_p, msk_p in tqdm(annotated_pairs, desc="Sweep: caching GPU tile predictions"):
        gt_mask = load_instance_mask(str(msk_p))
        if not np.any(gt_mask > 0):
            continue
        image = load_microscopy_image(str(img_p), percentile_norm=percentile_norm, apply_clahe=apply_clahe)
        tiles = tiler.tile_image_and_mask(image)
        tile_res = infer_tiles_batched(
            tiles, model_module, device, task_key, batch_size, min_thr, min_area, max_area, return_crops=True
        )
        cached.append((image.shape[0], image.shape[1], gt_mask, tile_res))

    stitcher = TileStitcher(
        iou_threshold=stitch_iou,
        min_area=min_area,
        max_area=max_area,
        gaussian_seam_weighting=gaussian_seam,
    )

    sweep_results = []
    for thr in sorted(thresholds):
        rows = []
        for h, w, gt_mask, tile_res in cached:
            filtered = []
            for tr in tile_res:
                keep_m, keep_s = [], []
                for m, sc in zip(tr["masks"], tr["scores"]):
                    if sc >= thr:
                        keep_m.append(m)
                        keep_s.append(sc)
                filtered.append({"masks": keep_m, "scores": keep_s, "coords": tr["coords"]})
            pred_label, _ = stitcher.stitch_tile_predictions(h, w, filtered, return_masks=False)
            metrics = compute_challenge_benchmark_metrics_from_labels(pred_label, gt_mask)
            rows.append(metrics)
        summary = aggregate_rows(rows)
        summary["score_threshold"] = thr
        sweep_results.append(summary)

    return sweep_results


def evaluate_checkpoint(
    weights_path: str,
    annotated_pairs: List[Tuple[Path, Path]],
    cfg: Dict[str, Any],
    device: torch.device,
    args,
    modality_map: Dict[str, str],
    out_dir: Path,
) -> Dict[str, Any]:
    ckpt_name = Path(weights_path).stem
    ckpt_out = out_dir / ckpt_name
    ckpt_out.mkdir(parents=True, exist_ok=True)

    print(f"\n[Eval] Loading checkpoint: {weights_path} on {device}...")
    model_module = load_trained_model(cfg, weights_path, device)

    percentile_norm = cfg["data"].get("percentile_norm", True)
    apply_clahe = cfg["data"].get("apply_clahe", False)
    score_th = args.score_threshold if args.score_threshold is not None else float(cfg["inference"].get("score_threshold", 0.25))
    stitch_iou = args.stitch_iou if args.stitch_iou is not None else float(cfg["inference"].get("iou_threshold_stitch", 0.5))
    min_area = args.min_area if args.min_area is not None else int(cfg["data"].get("min_cell_area", 15))
    raw_max_area = args.max_area if args.max_area is not None else cfg["data"].get("max_cell_area", None)
    max_area = int(raw_max_area) if (raw_max_area is not None and int(raw_max_area) > 0) else None

    per_image_rows: List[Dict[str, Any]] = []
    cached_for_errors: List[Tuple[float, Path, np.ndarray, np.ndarray, np.ndarray]] = []

    for img_p, msk_p in tqdm(annotated_pairs, desc=f"Evaluating {ckpt_name}"):
        gt_mask = load_instance_mask(str(msk_p))
        gt_count = int(len(np.unique(gt_mask)) - (1 if 0 in gt_mask else 0))
        if gt_count == 0:
            continue

        image = load_microscopy_image(str(img_p), percentile_norm=percentile_norm, apply_clahe=apply_clahe)
        t0 = time.perf_counter()
        pred_label, _ = predict_full_image(
            image=image,
            model_module=model_module,
            cfg=cfg,
            device=device,
            score_thresh=score_th,
            stitch_iou=stitch_iou,
            min_area=min_area,
            max_area=max_area,
            use_tta=args.tta if args.tta else None,
            use_multiscale=args.multiscale if args.multiscale else None,
            return_masks=False,
        )
        elapsed = time.perf_counter() - t0

        pred_count = int(pred_label.max())
        metrics = compute_challenge_benchmark_metrics_from_labels(pred_label, gt_mask)
        mod = infer_modality(img_p, modality_map)

        row = {
            "image": img_p.name,
            "modality": mod,
            "density_bucket": density_bucket(gt_count),
            "gt_count": gt_count,
            "pred_count": pred_count,
            "count_abs_err": abs(pred_count - gt_count),
            "runtime_s": round(elapsed, 3),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
        }
        per_image_rows.append(row)

        if args.save_error_maps != 0:
            cached_for_errors.append((float(metrics["F1_50"]), img_p, image, pred_label, gt_mask))

    # Save per-image CSV
    csv_path = ckpt_out / "per_image_metrics.csv"
    if per_image_rows:
        fieldnames = list(per_image_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_image_rows)

    # Save TP/FP/FN error maps (worst N or all)
    if args.save_error_maps != 0 and cached_for_errors:
        err_dir = ckpt_out / "error_maps"
        err_dir.mkdir(parents=True, exist_ok=True)
        cached_for_errors.sort(key=lambda x: x[0])
        to_save = cached_for_errors if args.save_error_maps < 0 else cached_for_errors[: args.save_error_maps]
        for f1_val, img_p, image, pred_label, gt_mask in to_save:
            err_vis = create_error_overlay(image, pred_label, gt_mask, iou_threshold=0.50)
            out_name = f"f1_{f1_val:.2f}_{img_p.stem}_errors.png"
            cv2.imwrite(str(err_dir / out_name), cv2.cvtColor(err_vis, cv2.COLOR_RGB2BGR))

    # Stratify by modality & density
    by_modality = defaultdict(list)
    by_density = defaultdict(list)
    for r in per_image_rows:
        by_modality[r["modality"]].append(r)
        by_density[r["density_bucket"]].append(r)

    sweep_table = None
    if args.sweep_thresholds:
        thr_list = [float(x.strip()) for x in args.sweep_thresholds.split(",") if x.strip()]
        if thr_list:
            sweep_table = run_threshold_sweep(
                annotated_pairs, model_module, cfg, device, thr_list, stitch_iou, min_area, max_area
            )

    return {
        "checkpoint": str(weights_path),
        "name": ckpt_name,
        "params": {
            "score_threshold": score_th,
            "stitch_iou": stitch_iou,
            "min_area": min_area,
            "max_area": max_area,
            "tta": bool(args.tta),
            "multiscale": bool(args.multiscale),
        },
        "overall": aggregate_rows(per_image_rows),
        "by_modality": {k: aggregate_rows(v) for k, v in sorted(by_modality.items())},
        "by_density": {k: aggregate_rows(v) for k, v in sorted(by_density.items())},
        "threshold_sweep": sweep_table,
    }


def write_markdown_report(reports: List[Dict[str, Any]], out_path: Path) -> None:
    lines = ["# CellOneFormer — Benchmark Evaluation Report", ""]
    lines.append("## 1. Checkpoint Comparison (Overall)")
    lines.append("")
    lines.append("| Checkpoint | Images | F1@0.5 | Precision | Recall | PQ@0.5 | SQ@0.5 | AP@50 | AP@75 | mAP@[50:95] | Splits | Merges | MAE Count | Time (s/img) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rep in reports:
        o = rep["overall"]
        lines.append(
            f"| `{rep['name']}` | {o.get('num_images', 0)} | **{o.get('F1_50', 0):.4f}** | "
            f"{o.get('Precision_50', 0):.4f} | {o.get('Recall_50', 0):.4f} | "
            f"{o.get('PQ_50', 0):.4f} | {o.get('SQ_50', 0):.4f} | "
            f"{o.get('AP_50', 0):.4f} | {o.get('AP_75', 0):.4f} | {o.get('mAP_50_95', 0):.4f} | "
            f"{o.get('total_splits', 0)} | {o.get('total_merges', 0)} | "
            f"{o.get('count_abs_err', 0):.1f} | {o.get('runtime_s', 0):.2f} |"
        )
    lines.append("")

    for rep in reports:
        lines.append(f"## 2. Stratified Breakdown — `{rep['name']}`")
        lines.append("")
        lines.append("### By Microscopy Modality")
        lines.append("| Modality | Images | F1@0.5 | Precision | Recall | PQ@0.5 | Splits | Merges |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mod, s in rep["by_modality"].items():
            lines.append(
                f"| {mod} | {s['num_images']} | {s['F1_50']:.4f} | {s['Precision_50']:.4f} | "
                f"{s['Recall_50']:.4f} | {s['PQ_50']:.4f} | {s['total_splits']} | {s['total_merges']} |"
            )
        lines.append("")
        lines.append("### By Cell Density")
        lines.append("| Density | Images | F1@0.5 | Precision | Recall | PQ@0.5 | MAE Count |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for dens, s in rep["by_density"].items():
            lines.append(
                f"| {dens} | {s['num_images']} | {s['F1_50']:.4f} | {s['Precision_50']:.4f} | "
                f"{s['Recall_50']:.4f} | {s['PQ_50']:.4f} | {s['count_abs_err']:.1f} |"
            )
        lines.append("")

        if rep.get("threshold_sweep"):
            lines.append("### Score Threshold Sweep")
            lines.append("| score_threshold | F1@0.5 | Precision | Recall | PQ@0.5 | AP@50 |")
            lines.append("|---:|---:|---:|---:|---:|---:|")
            for row in rep["threshold_sweep"]:
                lines.append(
                    f"| {row['score_threshold']:.2f} | **{row['F1_50']:.4f}** | {row['Precision_50']:.4f} | "
                    f"{row['Recall_50']:.4f} | {row['PQ_50']:.4f} | {row['AP_50']:.4f} |"
                )
            lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_image_mask_pairs(Path(args.input_dir))
    annotated_pairs = [(img_p, msk_p) for img_p, msk_p in pairs if msk_p is not None and msk_p.exists()]
    if args.max_images is not None and args.max_images > 0:
        annotated_pairs = annotated_pairs[: args.max_images]

    if not annotated_pairs:
        raise FileNotFoundError(
            f"No annotated (image, mask) pairs found in {args.input_dir}. "
            "Expected images/ and labels/ (or masks/) subdirectories, or flat *_label/*_mask files."
        )

    print(f"[Eval] Found {len(annotated_pairs)} annotated image(s) in {args.input_dir}")
    modality_map = load_modality_map(args.modality_csv)

    all_reports = []
    for w_path in args.weights:
        rep = evaluate_checkpoint(w_path, annotated_pairs, cfg, device, args, modality_map, out_dir)
        all_reports.append(rep)

    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "evaluation_report.md"
    json_path.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    write_markdown_report(all_reports, md_path)

    print("\n" + "=" * 60)
    print(f"[Eval] Evaluation complete!")
    print(f"  JSON report     : {json_path}")
    print(f"  Markdown report : {md_path}")
    for rep in all_reports:
        o = rep["overall"]
        print(
            f"  {rep['name']:30s} -> F1@0.5={o.get('F1_50', 0):.4f} | "
            f"P={o.get('Precision_50', 0):.4f} | R={o.get('Recall_50', 0):.4f} | "
            f"PQ={o.get('PQ_50', 0):.4f} | Splits={o.get('total_splits', 0)} | Merges={o.get('total_merges', 0)}"
        )
    print("=" * 60)


if __name__ == "__main__":
    main()
