"""
Unit tests for tiler, metrics, and stitcher modules.
"""

import numpy as np
import pytest

from src.dataset.tiler import SlidingWindowTiler
from src.utils.metrics import (
    compute_challenge_benchmark_metrics,
    compute_challenge_benchmark_metrics_from_labels,
    compute_iou_matrix,
    create_error_overlay,
    evaluate_instances_at_threshold,
)
from src.utils.morphometry import extract_cell_morphometry, summarize_morphometry
from src.inference.stitcher import TileStitcher


def test_tiler_coords_coverage():
    tiler = SlidingWindowTiler(tile_size=512, tile_overlap=64)
    h, w = 1200, 1600
    coords = tiler.compute_tile_coords(h, w)

    assert len(coords) > 0
    # Check that all coordinates are within image boundaries
    for y1, y2, x1, x2 in coords:
        assert 0 <= y1 < y2 <= h
        assert 0 <= x1 < x2 <= w
        assert (y2 - y1) == 512
        assert (x2 - x1) == 512


def test_iou_matrix():
    mask1 = np.zeros((100, 100), dtype=bool)
    mask1[10:30, 10:30] = True

    mask2 = np.zeros((100, 100), dtype=bool)
    mask2[10:30, 10:30] = True  # Exact duplicate

    mask3 = np.zeros((100, 100), dtype=bool)
    mask3[50:70, 50:70] = True  # Disjoint

    ious = compute_iou_matrix(np.array([mask1]), np.array([mask2, mask3]))
    assert np.isclose(ious[0, 0], 1.0)
    assert np.isclose(ious[0, 1], 0.0)


def test_stitcher_deduplication():
    stitcher = TileStitcher(iou_threshold=0.5, min_area=5)

    # Simulate two overlapping tiles detecting the exact same cell
    tile_results = [
        {
            "masks": [np.ones((50, 50), dtype=bool)],
            "scores": [0.95],
            "coords": (0, 100, 0, 100),
        },
        {
            "masks": [np.ones((50, 50), dtype=bool)],
            "scores": [0.85],
            "coords": (0, 100, 0, 100),
        },
    ]

    label_matrix, kept_masks = stitcher.stitch_tile_predictions(200, 200, tile_results)
    # The duplicate should be deduplicated, leaving exactly 1 cell
    assert len(kept_masks) == 1
    assert int(label_matrix.max()) == 1


def test_morphometry_extraction():
    label_matrix = np.zeros((100, 100), dtype=np.int32)
    label_matrix[10:30, 10:30] = 1  # 20x20 = 400 px
    label_matrix[50:70, 50:60] = 2  # 20x10 = 200 px

    rows = extract_cell_morphometry(label_matrix, pixel_size_um=0.5)
    assert len(rows) == 2
    assert rows[0]["area_px"] == 400
    assert rows[1]["area_px"] == 200
    assert np.isclose(rows[0]["area_um2"], 100.0)

    summary = summarize_morphometry(rows, label_matrix.shape)
    assert summary["cell_count"] == 2
    assert np.isclose(summary["confluence_pct"], 6.0)


def test_label_metrics_match_mask_metrics():
    gt_label = np.zeros((100, 100), dtype=np.int32)
    gt_label[10:30, 10:30] = 1
    gt_label[50:70, 50:70] = 2

    pred_label = np.zeros((100, 100), dtype=np.int32)
    pred_label[10:30, 10:30] = 1
    pred_label[52:70, 50:70] = 2

    gt_masks = np.array([gt_label == 1, gt_label == 2], dtype=bool)
    pred_masks = np.array([pred_label == 1, pred_label == 2], dtype=bool)

    m_masks = compute_challenge_benchmark_metrics(pred_masks, gt_masks)
    m_labels = compute_challenge_benchmark_metrics_from_labels(pred_label, gt_label)

    assert np.isclose(m_masks["AP@50"], m_labels["AP@50"])
    assert np.isclose(m_masks["AP@75"], m_labels["AP@75"])
    assert np.isclose(m_masks["mAP@[50:95]"], m_labels["mAP@[50:95]"])
    assert np.isclose(m_masks["F1"], m_labels["F1"])
    assert np.isclose(m_masks["PQ_50"], m_labels["PQ_50"])
    assert np.isclose(m_masks["Recall_50"], m_labels["Recall_50"])


def test_metrics_ap_pq_splits_merges():
    gt_label = np.zeros((100, 100), dtype=np.int32)
    gt_label[10:30, 10:30] = 1  # Cell 1 (split into 2 preds)
    gt_label[50:70, 10:30] = 2  # Cell 2 (missed FN)

    pred_label = np.zeros((100, 100), dtype=np.int32)
    pred_label[10:30, 10:20] = 1  # Half of GT 1
    pred_label[10:30, 20:30] = 2  # Other half of GT 1
    pred_label[75:95, 75:95] = 3  # Pure FP

    m = compute_challenge_benchmark_metrics_from_labels(pred_label, gt_label)
    assert m["TP_50"] == 1
    assert m["FP_50"] == 2
    assert m["FN_50"] == 1
    assert np.isclose(m["Precision_50"], 1.0 / 3.0)
    assert np.isclose(m["Recall_50"], 0.5)
    assert np.isclose(m["AP_50"], 1.0 / 4.0)  # TP / (TP + FP + FN)
    assert m["splits"] == 1
    assert m["merges"] == 0
    assert np.isclose(m["PQ_50"], m["SQ_50"] * m["RQ_50"])

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    overlay = create_error_overlay(img, pred_label, gt_label, iou_threshold=0.5)
    assert overlay.shape == (100, 100, 3)
    assert overlay.dtype == np.uint8


def test_stitcher_filters_truncated_interior_border():
    stitcher = TileStitcher(iou_threshold=0.5, min_area=5, tile_overlap=64)
    # Tile 1 covers (0..100, 0..100) of a (100, 160) image -> right edge x=100 is an interior seam.
    # A small truncated mask at x=[85..100] inside tile 1's outer overlap strip should be dropped,
    # while tile 2 (60..160) keeps the full cell cleanly.
    trunc_mask = np.zeros((100, 100), dtype=bool)
    trunc_mask[40:55, 85:100] = True  # touches right interior seam (lx2=100, lx1=85 >= 100-32)

    full_mask = np.zeros((100, 100), dtype=bool)
    full_mask[40:55, 25:55] = True  # global x=[85..115], away from seams in tile 2

    tile_results = [
        {"masks": [trunc_mask], "scores": [0.99], "coords": (0, 100, 0, 100)},
        {"masks": [full_mask], "scores": [0.80], "coords": (0, 100, 60, 160)},
    ]
    label_matrix, _ = stitcher.stitch_tile_predictions(100, 160, tile_results, return_masks=False)
    assert int(label_matrix.max()) == 1
    # Full cell area (15 * 30 = 450) should be preserved, not overwritten by truncated piece
    assert int((label_matrix == 1).sum()) == 450


def test_dataset_empty_tile_has_no_fake_circle(tmp_path):
    import cv2
    from src.dataset.dataset_loader import CellOneFormerDataset

    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    cv2.imwrite(str(img_dir / "tile0.png"), np.zeros((64, 64, 3), dtype=np.uint8))
    cv2.imwrite(str(msk_dir / "tile0_mask.png"), np.zeros((64, 64), dtype=np.uint16))

    class DummyProcessor:
        image_processor = None
        tokenizer = None

    ds = CellOneFormerDataset(
        images_dir=str(img_dir),
        masks_dir=str(msk_dir),
        processor=DummyProcessor(),
        is_train=True,
    )
    item = ds[0]
    assert "mask_labels" not in item


def test_stitcher_tta_consensus_fusion():
    stitcher = TileStitcher(iou_threshold=0.5, min_area=5, tta_consensus_min_score=0.65)

    # Cell A detected across all 3 TTA views (slightly shifted masks -> should fuse cleanly into 1 cell)
    m_a0 = np.zeros((100, 100), dtype=bool)
    m_a0[10:30, 10:30] = True
    m_a1 = np.zeros((100, 100), dtype=bool)
    m_a1[11:31, 10:30] = True
    m_a2 = np.zeros((100, 100), dtype=bool)
    m_a2[10:30, 11:31] = True

    # Weak single-view hallucination (only in view 1, score=0.35 < 0.65 -> should be rejected)
    m_fp = np.zeros((100, 100), dtype=bool)
    m_fp[60:80, 60:80] = True

    tile_results = [
        {"masks": [m_a0], "scores": [0.80], "coords": (0, 100, 0, 100), "view_id": 0},
        {"masks": [m_a1, m_fp], "scores": [0.78, 0.35], "coords": (0, 100, 0, 100), "view_id": 1},
        {"masks": [m_a2], "scores": [0.82], "coords": (0, 100, 0, 100), "view_id": 2},
    ]

    label_matrix, kept_masks = stitcher.stitch_tile_predictions(100, 100, tile_results, return_masks=True)
    # Only consensus Cell A survives; single-view weak FP is rejected
    assert int(label_matrix.max()) == 1
    assert len(kept_masks) == 1
    assert label_matrix[20, 20] == 1
    assert label_matrix[70, 70] == 0


def test_stitcher_preserves_large_100x_cells_when_max_area_none():
    # Simulates a large 100x brightfield leukocyte (250x250 = 62,500 px)
    stitcher = TileStitcher(iou_threshold=0.5, min_area=15, max_area=None)
    big_crop = np.ones((250, 250), dtype=bool)
    tile_results = [
        {
            "masks": [(50, 300, 50, 300, big_crop)],
            "scores": [0.90],
            "coords": (0, 512, 0, 512),
        }
    ]
    label_matrix, _ = stitcher.stitch_tile_predictions(512, 512, tile_results, return_masks=False)
    assert int(label_matrix.max()) == 1
    assert int((label_matrix == 1).sum()) == 62500


def test_project_scaled_tile_results_half_scale():
    from src.inference.predict import project_scaled_tile_results

    # 40x40 mask in 0.5x image -> 80x80 = 6400 px mask in full-res 1024x1024 image
    crop_half = np.ones((40, 40), dtype=bool)
    scaled_results = [
        {
            "masks": [(100, 140, 120, 160, crop_half)],
            "scores": [0.85],
            "coords": (0, 512, 0, 512),
        }
    ]
    proj = project_scaled_tile_results(
        scaled_results,
        scale_y=2.0,
        scale_x=2.0,
        orig_h=1024,
        orig_w=1024,
        min_full_area=1000,
    )
    assert len(proj) == 1
    assert proj[0]["coords"] == (0, 1024, 0, 1024)
    py1, py2, px1, px2, up_crop = proj[0]["masks"][0]
    assert (py1, py2, px1, px2) == (200, 280, 240, 320)
    assert up_crop.shape == (80, 80)
    assert int(up_crop.sum()) == 6400
