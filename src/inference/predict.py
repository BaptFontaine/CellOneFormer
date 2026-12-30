"""
End-to-end inference pipeline for full-field microscopy images.
Slices large images into tiles, predicts cell masks with OneFormer,
stitches them back into global instance maps with Soft-IoU suppression,
and optionally extracts per-cell morphometric features.
"""

import os
import sys
import argparse
import yaml
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to sys.path so 'from src...' always resolves cleanly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch
from PIL import Image

from src.dataset.tiler import SlidingWindowTiler, load_microscopy_image, load_instance_mask
from src.inference.stitcher import TileStitcher
from src.models.oneformer_wrapper import CellOneFormerModule
from src.utils.metrics import compute_challenge_benchmark_metrics, compute_challenge_benchmark_metrics_from_labels
from src.utils.morphometry import (
    extract_cell_morphometry,
    save_morphometry_csv,
    summarize_morphometry,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict cell instances on full-field microscopy images")
    parser.add_argument("--image", type=str, required=True, help="Path to input microscopy image")
    parser.add_argument("--mask", type=str, default=None, help="Optional path to ground-truth mask for evaluation")
    parser.add_argument("--weights", type=str, default=None, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--output-dir", type=str, default="predictions", help="Directory to save output masks and visualisations")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda/cpu)")
    parser.add_argument("--batch-size", type=int, default=None, help="Tile inference batch size")
    parser.add_argument("--score-threshold", type=float, default=None, help="Detection confidence threshold")
    parser.add_argument("--stitch-iou", type=float, default=None, help="Soft-IoU seam deduplication threshold")
    parser.add_argument("--min-area", type=int, default=None, help="Minimum cell area in pixels")
    parser.add_argument("--max-area", type=int, default=None, help="Maximum cell area in pixels")
    parser.add_argument("--tile-overlap", type=int, default=None, help="Tile overlap in pixels")
    parser.add_argument("--tta", action="store_true", help="Enable Test-Time Augmentation (flips)")
    parser.add_argument("--multiscale", action="store_true", help="Enable 0.5x + 1.0x multi-scale inference for large cells (e.g. 100x brightfield)")
    parser.add_argument("--morphometry", action="store_true", help="Export per-cell morphometry CSV")
    parser.add_argument("--pixel-size-um", type=float, default=None, help="Optional pixel size in micrometers for calibrated area")
    return parser.parse_args()


def colorize_instance_mask(label_matrix: np.ndarray) -> np.ndarray:
    """Assigns random distinct colors to each cell instance for visual inspection."""
    h, w = label_matrix.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    num_cells = int(label_matrix.max())

    if num_cells == 0:
        return colored

    np.random.seed(42)
    colors = np.random.randint(60, 255, size=(num_cells + 1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # Background is black

    colored = colors[label_matrix]
    return colored


def create_overlay(image: np.ndarray, label_matrix: np.ndarray) -> np.ndarray:
    """Renders colored instance masks and crisp white contours onto the RGB microscopy image."""
    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = np.stack([overlay] * 3, axis=-1)
    elif overlay.shape[-1] > 3:
        overlay = overlay[..., :3]

    num_cells = int(label_matrix.max())
    if num_cells == 0:
        return overlay

    colored_vis = colorize_instance_mask(label_matrix)
    cell_mask = label_matrix > 0
    overlay[cell_mask] = (
        (overlay[cell_mask].astype(np.uint16) * 45 + colored_vis[cell_mask].astype(np.uint16) * 55) // 100
    ).astype(np.uint8)

    # Vectorized O(1) cell boundary rendering (avoids O(num_cells) full-image findContours loops)
    border = np.zeros(label_matrix.shape, dtype=bool)
    border[1:, :] |= label_matrix[1:, :] != label_matrix[:-1, :]
    border[:-1, :] |= label_matrix[:-1, :] != label_matrix[1:, :]
    border[:, 1:] |= label_matrix[:, 1:] != label_matrix[:, :-1]
    border[:, :-1] |= label_matrix[:, :-1] != label_matrix[:, 1:]
    border &= cell_mask
    overlay[border] = (255, 255, 255)
    return overlay


def load_trained_model(
    cfg: Dict[str, Any],
    weights_path: Optional[str],
    device: torch.device,
) -> CellOneFormerModule:
    """Loads CellOneFormerModule in eval mode from a raw state_dict or full training checkpoint."""
    num_queries = cfg["model"]["num_queries"]
    state_dict = None
    if weights_path and os.path.exists(weights_path):
        payload = torch.load(weights_path, map_location=device)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            state_dict = payload["model_state_dict"]
        else:
            state_dict = payload
        for k, v in state_dict.items():
            if "query_embed.weight" in k and hasattr(v, "shape"):
                num_queries = int(v.shape[0])
                break

    model_module = CellOneFormerModule(
        pretrained_model_name=cfg["model"]["pretrained_model_name"],
        num_classes=cfg["model"]["num_classes"],
        num_queries=num_queries,
        is_training=False,
    )
    if state_dict is not None:
        model_module.load_state_dict(state_dict, strict=False)

    model_module.to(device)
    model_module.eval()
    return model_module


def infer_tiles_batched(
    tiles: list,
    model_module: CellOneFormerModule,
    device: torch.device,
    task_key: str,
    batch_size: int,
    score_thresh: float,
    min_area: int,
    max_area: Optional[int] = None,
    return_crops: bool = False,
) -> list:
    """
    Runs batched GPU/CPU inference across overlapping tiles.
    Uses the exact same ImageNet/processor mean-std normalization as CellOneFormerDataset
    so training and inference never diverge due to implicit HuggingFace resizing.
    """
    img_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    img_std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    rescale_factor = 1.0 / 255.0
    cached_task_inputs = None

    proc = getattr(model_module, "processor", None)
    if proc is not None:
        ip = getattr(proc, "image_processor", None)
        if ip is not None:
            if getattr(ip, "image_mean", None) is not None:
                img_mean = np.array(ip.image_mean, dtype=np.float32).reshape(1, 1, 3)
            if getattr(ip, "image_std", None) is not None:
                img_std = np.array(ip.image_std, dtype=np.float32).reshape(1, 1, 3)
            if getattr(ip, "rescale_factor", None) is not None:
                rescale_factor = float(ip.rescale_factor)
        tok = getattr(proc, "tokenizer", None)
        if tok is not None:
            task_seq_len = getattr(proc, "task_seq_len", 77)
            cached_task_inputs = tok(
                [f"the task is {task_key}"],
                padding="max_length",
                max_length=task_seq_len,
                return_tensors="pt",
            )["input_ids"].to(device)

    tile_results = []
    with torch.inference_mode():
        for start_idx in range(0, len(tiles), batch_size):
            batch_tiles = tiles[start_idx : start_idx + batch_size]
            target_sizes = [(t["image"].shape[0], t["image"].shape[1]) for t in batch_tiles]

            pv_list = []
            pm_list = []
            for t in batch_tiles:
                arr = t["image"]
                if arr.ndim == 2:
                    arr = np.stack([arr] * 3, axis=-1)
                elif arr.shape[-1] > 3:
                    arr = arr[..., :3]
                norm = (arr.astype(np.float32) * rescale_factor - img_mean) / img_std
                pv_list.append(torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1))))
                pm_list.append(torch.ones((arr.shape[0], arr.shape[1]), dtype=torch.long))

            pixel_values = torch.stack(pv_list).to(device, non_blocking=True)
            pixel_mask = torch.stack(pm_list).to(device, non_blocking=True)
            task_inputs = (
                cached_task_inputs.repeat(len(batch_tiles), 1)
                if cached_task_inputs is not None
                else None
            )

            outputs = model_module(
                pixel_values=pixel_values,
                pixel_mask=pixel_mask,
                task_inputs=task_inputs,
            )
            post_processed = model_module.post_process_instances(
                outputs,
                target_sizes=target_sizes,
                threshold=score_thresh,
                min_area=min_area,
                max_area=max_area,
                return_crops=return_crops,
            )

            for b_idx, tile in enumerate(batch_tiles):
                res = post_processed[b_idx] if b_idx < len(post_processed) else {}
                tile_masks = []
                tile_scores = []
                if "masks" in res and len(res["masks"]) > 0:
                    tile_masks = res["masks"]
                    tile_scores = res.get("scores", [1.0] * len(tile_masks))
                elif "segmentation" in res:
                    inst_map = res["segmentation"]
                    if isinstance(inst_map, torch.Tensor):
                        inst_map = inst_map.cpu().numpy()
                    for uid in np.unique(inst_map):
                        if uid > 0:
                            tile_masks.append(inst_map == uid)
                            tile_scores.append(1.0)

                tile_results.append({
                    "masks": tile_masks,
                    "scores": tile_scores,
                    "coords": tile["coords"],
                })
    return tile_results


def project_scaled_tile_results(
    scaled_results: List[Dict[str, Any]],
    scale_y: float,
    scale_x: float,
    orig_h: int,
    orig_w: int,
    min_full_area: int = 1000,
    score_scale: float = 0.98,
    view_id: int = 0,
) -> List[Dict[str, Any]]:
    """
    Projects tile predictions from a downscaled image (e.g. 0.5x) back to full-resolution
    coordinates without allocating full-frame boolean arrays.
    """
    projected = []
    for res in scaled_results:
        sy1, sy2, sx1, sx2 = res["coords"]
        fy1 = max(0, int(round(sy1 * scale_y)))
        fy2 = min(orig_h, int(round(sy2 * scale_y)))
        fx1 = max(0, int(round(sx1 * scale_x)))
        fx2 = min(orig_w, int(round(sx2 * scale_x)))
        full_tile_h = fy2 - fy1
        full_tile_w = fx2 - fx1
        if full_tile_h <= 0 or full_tile_w <= 0:
            continue

        proj_masks = []
        proj_scores = []
        for m, sc in zip(res.get("masks", []), res.get("scores", [])):
            if isinstance(m, tuple) and len(m) == 5:
                ly1, ly2, lx1, lx2, crop = m
                py1 = max(0, int(round(ly1 * scale_y)))
                py2 = min(full_tile_h, max(py1 + 1, int(round(ly2 * scale_y))))
                px1 = max(0, int(round(lx1 * scale_x)))
                px2 = min(full_tile_w, max(px1 + 1, int(round(lx2 * scale_x))))
                up_crop = cv2.resize(
                    crop.astype(np.uint8),
                    (px2 - px1, py2 - py1),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                if int(up_crop.sum()) < min_full_area:
                    continue
                proj_masks.append((py1, py2, px1, px2, up_crop))
                proj_scores.append(float(sc) * score_scale)
            else:
                up_mask = cv2.resize(
                    m.astype(np.uint8),
                    (full_tile_w, full_tile_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                if int(up_mask.sum()) < min_full_area:
                    continue
                proj_masks.append(up_mask)
                proj_scores.append(float(sc) * score_scale)

        if proj_masks:
            projected.append({
                "masks": proj_masks,
                "scores": proj_scores,
                "coords": (fy1, fy2, fx1, fx2),
                "view_id": view_id,
            })
    return projected


def predict_full_image(
    image: np.ndarray,
    model_module: CellOneFormerModule,
    cfg: Dict[str, Any],
    device: torch.device,
    score_thresh: Optional[float] = None,
    stitch_iou: Optional[float] = None,
    min_area: Optional[int] = None,
    max_area: Optional[int] = None,
    tile_overlap: Optional[int] = None,
    batch_size: Optional[int] = None,
    use_tta: Optional[bool] = None,
    use_multiscale: Optional[bool] = None,
    return_masks: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Runs end-to-end tiled inference + optional 0.5x multi-scale pass + optional TTA + Soft-IoU stitching.
    Returns (label_matrix, kept_masks).
    """
    orig_h, orig_w = image.shape[:2]
    tile_size = int(cfg["inference"].get("tile_size", 512))
    overlap = int(tile_overlap if tile_overlap is not None else cfg["inference"].get("tile_overlap", 64))
    bs = int(batch_size or cfg["inference"].get("batch_size", 4))
    s_th = float(score_thresh if score_thresh is not None else cfg["inference"].get("score_threshold", 0.25))
    min_a = int(min_area if min_area is not None else cfg["data"].get("min_cell_area", 15))
    raw_max_a = max_area if max_area is not None else cfg["data"].get("max_cell_area", None)
    max_a = int(raw_max_a) if (raw_max_a is not None and int(raw_max_a) > 0) else None
    st_iou = float(stitch_iou if stitch_iou is not None else cfg["inference"].get("iou_threshold_stitch", 0.5))
    gaussian_seam = bool(cfg["inference"].get("gaussian_seam_weighting", True))
    tta = bool(use_tta if use_tta is not None else cfg["inference"].get("tta", False))
    multiscale = bool(use_multiscale if use_multiscale is not None else cfg["inference"].get("multiscale", False))

    tiler = SlidingWindowTiler(tile_size=tile_size, tile_overlap=overlap, min_cell_area=min_a)
    tiles = tiler.tile_image_and_mask(image)

    task_name = cfg["model"].get("task", "instance").lower()
    task_key = "instance" if "instance" in task_name else ("semantic" if "semantic" in task_name else "panoptic")

    tile_results = infer_tiles_batched(
        tiles, model_module, device, task_key, bs, s_th, min_a, max_a, return_crops=True
    )
    for res in tile_results:
        res["view_id"] = 0

    if multiscale and max(orig_h, orig_w) >= int(tile_size * 1.25):
        half_h = max(1, orig_h // 2)
        half_w = max(1, orig_w // 2)
        half_img = cv2.resize(image, (half_w, half_h), interpolation=cv2.INTER_AREA)
        half_tiles = tiler.tile_image_and_mask(half_img)
        half_results = infer_tiles_batched(
            half_tiles,
            model_module,
            device,
            task_key,
            bs,
            s_th,
            max(8, min_a // 4),
            None,
            return_crops=True,
        )
        tile_results.extend(
            project_scaled_tile_results(
                half_results,
                scale_y=orig_h / float(half_h),
                scale_x=orig_w / float(half_w),
                orig_h=orig_h,
                orig_w=orig_w,
                min_full_area=max(min_a, 1000),
                score_scale=0.98,
                view_id=0,
            )
        )

    if tta:
        for view_idx, flip_mode in enumerate(("hflip", "vflip"), start=1):
            flipped_img = np.fliplr(image).copy() if flip_mode == "hflip" else np.flipud(image).copy()
            f_tiles = tiler.tile_image_and_mask(flipped_img)
            f_results = infer_tiles_batched(
                f_tiles, model_module, device, task_key, bs, s_th, min_a, max_a, return_crops=True
            )
            for res in f_results:
                y1, y2, x1, x2 = res["coords"]
                vh, vw = min(orig_h, y2) - y1, min(orig_w, x2) - x1
                if vh <= 0 or vw <= 0:
                    continue
                inv_masks = []
                inv_scores = []
                for m, sc in zip(res["masks"], res["scores"]):
                    if isinstance(m, tuple) and len(m) == 5:
                        ly1, ly2, lx1, lx2, crop = m
                        cy1, cy2 = max(0, ly1), min(vh, ly2)
                        cx1, cx2 = max(0, lx1), min(vw, lx2)
                        if cy2 <= cy1 or cx2 <= cx1:
                            continue
                        sub = crop[cy1 - ly1 : cy2 - ly1, cx1 - lx1 : cx2 - lx1]
                        if flip_mode == "hflip":
                            inv_masks.append((cy1, cy2, vw - cx2, vw - cx1, np.fliplr(sub)))
                        else:
                            inv_masks.append((vh - cy2, vh - cy1, cx1, cx2, np.flipud(sub)))
                    else:
                        inv_masks.append(np.fliplr(m[:vh, :vw]) if flip_mode == "hflip" else np.flipud(m[:vh, :vw]))
                    inv_scores.append(sc)
                if flip_mode == "hflip":
                    inv_coords = (y1, y1 + vh, orig_w - (x1 + vw), orig_w - x1)
                else:
                    inv_coords = (orig_h - (y1 + vh), orig_h - y1, x1, x1 + vw)
                tile_results.append({
                    "masks": inv_masks,
                    "scores": inv_scores,
                    "coords": inv_coords,
                    "view_id": view_idx,
                })

    stitcher = TileStitcher(
        iou_threshold=st_iou,
        min_area=min_a,
        max_area=max_a,
        gaussian_seam_weighting=gaussian_seam,
        tile_overlap=overlap,
    )
    return stitcher.stitch_tile_predictions(orig_h, orig_w, tile_results, return_masks=return_masks)


def main():
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    percentile_norm = cfg["data"].get("percentile_norm", True)
    apply_clahe = cfg["data"].get("apply_clahe", False)

    print(f"[Inference] Loading image: {args.image}")
    image = load_microscopy_image(args.image, percentile_norm=percentile_norm, apply_clahe=apply_clahe)

    if args.weights and os.path.exists(args.weights):
        print(f"[Inference] Loading trained weights from {args.weights}...")
    else:
        print("[Inference] No weights provided; running zero-shot with base weights.")

    model_module = load_trained_model(cfg, args.weights, device)

    label_matrix, _ = predict_full_image(
        image=image,
        model_module=model_module,
        cfg=cfg,
        device=device,
        score_thresh=args.score_threshold,
        stitch_iou=args.stitch_iou,
        min_area=args.min_area,
        max_area=args.max_area,
        tile_overlap=args.tile_overlap,
        batch_size=args.batch_size,
        use_tta=args.tta if args.tta else None,
        use_multiscale=args.multiscale if args.multiscale else None,
        return_masks=False,
    )

    num_detected_cells = int(label_matrix.max())
    print(f"[Inference] Stitched predictions: detected {num_detected_cells} individual cells.")

    stem = Path(args.image).stem
    out_mask_path = output_dir / f"{stem}_pred_mask.png"
    cv2.imwrite(str(out_mask_path), label_matrix.astype(np.uint16))

    overlay = create_overlay(image, label_matrix)
    out_vis_path = output_dir / f"{stem}_overlay.png"
    cv2.imwrite(str(out_vis_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"[Inference] Saved label mask to: {out_mask_path}")
    print(f"[Inference] Saved overlay to:    {out_vis_path}")

    if args.morphometry:
        rows = extract_cell_morphometry(label_matrix, image=image, pixel_size_um=args.pixel_size_um)
        out_csv_path = output_dir / f"{stem}_cells.csv"
        save_morphometry_csv(rows, str(out_csv_path))
        summary = summarize_morphometry(rows, image.shape)
        print(f"[Morphometry] Saved {len(rows)} cells to: {out_csv_path}")
        print(f"[Morphometry] Confluence: {summary['confluence_pct']}% | Mean area: {summary['mean_area_px']} px | Mean circularity: {summary['mean_circularity']}")

    if args.mask and os.path.exists(args.mask):
        gt_mask = load_instance_mask(args.mask)
        if np.any(gt_mask > 0):
            metrics = compute_challenge_benchmark_metrics_from_labels(label_matrix, gt_mask)
            print("\n" + "=" * 40)
            print(" Benchmark Evaluation Metrics")
            print("=" * 40)
            for k, v in metrics.items():
                print(f"  {k:12s} : {v:.4f}" if isinstance(v, float) else f"  {k:12s} : {v}")
            print("=" * 40)


if __name__ == "__main__":
    main()
