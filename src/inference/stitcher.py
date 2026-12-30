"""
Tile stitching and mask deduplication module.
Reconstructs full-field microscopy images from overlapping tile predictions
using soft-IoU suppression across seams.
"""

from collections import defaultdict
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional


class TileStitcher:
    """
    Assembles predicted instance masks from sliding-window tiles back into a single full-resolution image.
    Supports Gaussian center-weighting at tile seams and fast bounding-box IoU suppression.
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        min_area: int = 15,
        max_area: Optional[int] = None,
        gaussian_seam_weighting: bool = True,
        tile_overlap: int = 0,
        tta_consensus_min_score: float = 0.65,
    ):
        self.iou_threshold = iou_threshold
        self.min_area = min_area
        self.max_area = max_area if (max_area is not None and int(max_area) > 0) else None
        self.gaussian_seam_weighting = gaussian_seam_weighting
        self.tile_overlap = max(0, int(tile_overlap))
        self.tta_consensus_min_score = float(tta_consensus_min_score)

    def _is_truncated_interior_border_mask(
        self,
        ly1: int,
        ly2: int,
        lx1: int,
        lx2: int,
        y1_v: int,
        y2_v: int,
        x1_v: int,
        x2_v: int,
        full_height: int,
        full_width: int,
    ) -> bool:
        """
        Returns True if a mask is truncated along an *interior* tile seam (not a global image border)
        and lies completely within the outer half of the overlap strip, where the neighboring tile
        sees the full untruncated cell.
        """
        if self.tile_overlap <= 4:
            return False
        half_ov = self.tile_overlap // 2
        valid_h = y2_v - y1_v
        valid_w = x2_v - x1_v

        # Top interior seam
        if y1_v > 0 and ly1 <= 1 and ly2 <= half_ov:
            return True
        # Bottom interior seam
        if y2_v < full_height and ly2 >= valid_h - 1 and ly1 >= valid_h - half_ov:
            return True
        # Left interior seam
        if x1_v > 0 and lx1 <= 1 and lx2 <= half_ov:
            return True
        # Right interior seam
        if x2_v < full_width and lx2 >= valid_w - 1 and lx1 >= valid_w - half_ov:
            return True
        return False

    @staticmethod
    def _compute_center_weight_from_coords(ys: np.ndarray, xs: np.ndarray, tile_h: int, tile_w: int) -> float:
        """
        Computes a spatial confidence multiplier in [0.65, 1.0] that favors masks near the
        center of a tile over masks truncated at tile borders.
        """
        if len(ys) == 0:
            return 0.65
        cy = float(np.mean(ys))
        cx = float(np.mean(xs))
        dy = (cy - tile_h / 2.0) / max(1.0, tile_h / 2.0)
        dx = (cx - tile_w / 2.0) / max(1.0, tile_w / 2.0)
        dist_sq = dy * dy + dx * dx
        return float(0.65 + 0.35 * np.exp(-1.5 * dist_sq))

    def stitch_tile_predictions(
        self,
        full_height: int,
        full_width: int,
        tile_results: List[Dict],
        return_masks: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Args:
            full_height: height of original microscopy image
            full_width: width of original microscopy image
            tile_results: list of dicts, each with:
                - 'masks': List of boolean 2D masks
                - 'scores': List of float confidence scores
                - 'coords': (y1, y2, x1, x2) in original image coordinates
            return_masks: whether to materialize the (N_cells, H, W) boolean stack.
                Set False for large whole-field images to avoid multi-GB RAM spikes.
        Returns:
            label_matrix: (full_height, full_width) int32 map where each cell has a unique integer ID >= 1
            kept_masks: (N_cells, full_height, full_width) boolean array, or None if return_masks=False
        """
        all_crops = []
        all_bboxes = []
        all_areas = []
        all_scores = []
        all_views = []

        # 1. Store each candidate mask as a tight bounding-box crop (avoids N x H x W RAM explosion)
        for res in tile_results:
            y1, y2, x1, x2 = res["coords"]
            masks = res.get("masks", [])
            scores = res.get("scores", [])
            view_id = int(res.get("view_id", 0))

            target_h = y2 - y1
            target_w = x2 - x1
            y1_v, y2_v = max(0, y1), min(full_height, y2)
            x1_v, x2_v = max(0, x1), min(full_width, x2)
            valid_h, valid_w = y2_v - y1_v, x2_v - x1_v
            if valid_h <= 0 or valid_w <= 0:
                continue

            for idx, mask in enumerate(masks):
                score = float(scores[idx]) if len(scores) > idx else 1.0

                if isinstance(mask, tuple) and len(mask) == 5:
                    c_y1, c_y2, c_x1, c_x2, c_crop = mask
                    cy1, cy2 = max(0, int(c_y1)), min(valid_h, int(c_y2))
                    cx1, cx2 = max(0, int(c_x1)), min(valid_w, int(c_x2))
                    if cy2 <= cy1 or cx2 <= cx1:
                        continue
                    sub_crop = c_crop[cy1 - c_y1 : cy2 - c_y1, cx1 - c_x1 : cx2 - c_x1]
                    ys_rel, xs_rel = np.nonzero(sub_crop)
                    mask_area = len(ys_rel)
                    if mask_area < self.min_area or (self.max_area is not None and mask_area > self.max_area):
                        continue
                    ys = ys_rel + cy1
                    xs = xs_rel + cx1
                    if self.gaussian_seam_weighting:
                        score *= self._compute_center_weight_from_coords(ys, xs, valid_h, valid_w)
                    ty1, ty2 = int(ys.min()), int(ys.max()) + 1
                    tx1, tx2 = int(xs.min()), int(xs.max()) + 1
                    if self._is_truncated_interior_border_mask(
                        ty1, ty2, tx1, tx2, y1_v, y2_v, x1_v, x2_v, full_height, full_width
                    ):
                        continue
                    by1, by2 = ty1 + y1_v, ty2 + y1_v
                    bx1, bx2 = tx1 + x1_v, tx2 + x1_v
                    tight_crop = sub_crop[ty1 - cy1 : ty2 - cy1, tx1 - cx1 : tx2 - cx1].copy()
                else:
                    # Ensure mask is exactly target_h x target_w (handles any resolution difference)
                    if mask.shape[0] != target_h or mask.shape[1] != target_w:
                        mask = cv2.resize(
                            mask.astype(np.uint8),
                            (target_w, target_h),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                    else:
                        mask = mask.astype(bool, copy=False)

                    cropped_mask = mask[:valid_h, :valid_w]
                    ys, xs = np.nonzero(cropped_mask)
                    mask_area = len(ys)
                    if mask_area < self.min_area or (self.max_area is not None and mask_area > self.max_area):
                        continue

                    if self.gaussian_seam_weighting:
                        score *= self._compute_center_weight_from_coords(ys, xs, valid_h, valid_w)

                    ly1, ly2 = int(ys.min()), int(ys.max()) + 1
                    lx1, lx2 = int(xs.min()), int(xs.max()) + 1
                    if self._is_truncated_interior_border_mask(
                        ly1, ly2, lx1, lx2, y1_v, y2_v, x1_v, x2_v, full_height, full_width
                    ):
                        continue
                    by1, by2 = ly1 + y1_v, ly2 + y1_v
                    bx1, bx2 = lx1 + x1_v, lx2 + x1_v
                    tight_crop = cropped_mask[ly1:ly2, lx1:lx2].copy()

                all_crops.append(tight_crop)
                all_bboxes.append((by1, by2, bx1, bx2))
                all_areas.append(mask_area)
                all_scores.append(score)
                all_views.append(view_id)

        if len(all_crops) == 0:
            empty_masks = np.empty((0, full_height, full_width), dtype=bool) if return_masks else None
            return np.zeros((full_height, full_width), dtype=np.int32), empty_masks

        distinct_views = set(all_views)
        num_views = len(distinct_views)
        use_wmf = num_views > 1

        all_scores_arr = np.array(all_scores)

        # 2. Sort by confidence descending
        order = np.argsort(-all_scores_arr)
        kept_entries = []  # list of (fused_score, bbox, tight_crop)

        # 3. Spatial-grid Soft-IoU suppression (or Weighted Mask Fusion when multi-view TTA is active)
        bucket_size = 128
        grid = defaultdict(list)
        for pos, idx in enumerate(order):
            by1, by2, bx1, bx2 = all_bboxes[idx]
            for gy in range(by1 // bucket_size, (by2 - 1) // bucket_size + 1):
                for gx in range(bx1 // bucket_size, (bx2 - 1) // bucket_size + 1):
                    grid[(gy, gx)].append(pos)

        suppressed = np.zeros(len(order), dtype=bool)

        for pos_i, idx_i in enumerate(order):
            if suppressed[idx_i]:
                continue

            crop_i = all_crops[idx_i]
            by1_i, by2_i, bx1_i, bx2_i = all_bboxes[idx_i]
            area_i = all_areas[idx_i]
            cluster_indices = [idx_i]

            seen_pos = set()
            for gy in range(by1_i // bucket_size, (by2_i - 1) // bucket_size + 1):
                for gx in range(bx1_i // bucket_size, (bx2_i - 1) // bucket_size + 1):
                    for pos_j in grid[(gy, gx)]:
                        if pos_j <= pos_i or pos_j in seen_pos:
                            continue
                        seen_pos.add(pos_j)
                        idx_j = order[pos_j]
                        if suppressed[idx_j]:
                            continue

                        by1_j, by2_j, bx1_j, bx2_j = all_bboxes[idx_j]
                        if by2_i <= by1_j or by2_j <= by1_i or bx2_i <= bx1_j or bx2_j <= bx1_i:
                            continue

                        iy1, iy2 = max(by1_i, by1_j), min(by2_i, by2_j)
                        ix1, ix2 = max(bx1_i, bx1_j), min(bx2_i, bx2_j)

                        crop_j = all_crops[idx_j]
                        sub_i = crop_i[iy1 - by1_i : iy2 - by1_i, ix1 - bx1_i : ix2 - bx1_i]
                        sub_j = crop_j[iy1 - by1_j : iy2 - by1_j, ix1 - bx1_j : ix2 - bx1_j]
                        intersection = int(np.logical_and(sub_i, sub_j).sum())
                        if intersection == 0:
                            continue

                        area_j = all_areas[idx_j]
                        union = area_i + area_j - intersection
                        iou = intersection / union if union > 0 else 0.0
                        io_min = intersection / min(area_i, area_j) if min(area_i, area_j) > 0 else 0.0

                        if iou >= self.iou_threshold or io_min >= 0.65:
                            suppressed[idx_j] = True
                            if use_wmf:
                                cluster_indices.append(idx_j)

            if not use_wmf:
                kept_entries.append((all_scores[idx_i], all_bboxes[idx_i], crop_i))
                continue

            # Consensus Weighted Mask Fusion across TTA views
            cluster_views = {all_views[m] for m in cluster_indices}
            n_matched_views = len(cluster_views)
            if num_views >= 3 and n_matched_views == 1 and all_scores[idx_i] < self.tta_consensus_min_score:
                # Reject weak single-view hallucinations not confirmed by any flipped view
                continue

            if len(cluster_indices) == 1:
                consensus_boost = 0.65 + 0.35 * (n_matched_views / num_views)
                kept_entries.append((all_scores[idx_i] * consensus_boost, all_bboxes[idx_i], crop_i))
            else:
                uy1 = min(all_bboxes[m][0] for m in cluster_indices)
                uy2 = max(all_bboxes[m][1] for m in cluster_indices)
                ux1 = min(all_bboxes[m][2] for m in cluster_indices)
                ux2 = max(all_bboxes[m][3] for m in cluster_indices)
                acc = np.zeros((uy2 - uy1, ux2 - ux1), dtype=np.float32)
                w_sum = 0.0
                for m in cluster_indices:
                    my1, my2, mx1, mx2 = all_bboxes[m]
                    w_m = max(1e-4, float(all_scores[m]))
                    acc[my1 - uy1 : my2 - uy1, mx1 - ux1 : mx2 - ux1] += w_m * all_crops[m]
                    w_sum += w_m
                fused_bin = (acc / w_sum) >= 0.5
                ys_f, xs_f = np.nonzero(fused_bin)
                if len(ys_f) < self.min_area or (self.max_area is not None and len(ys_f) > self.max_area):
                    continue
                fy1, fy2 = int(ys_f.min()), int(ys_f.max()) + 1
                fx1, fx2 = int(xs_f.min()), int(xs_f.max()) + 1
                fused_crop = fused_bin[fy1:fy2, fx1:fx2].copy()
                fused_bbox = (uy1 + fy1, uy1 + fy2, ux1 + fx1, ux1 + fx2)
                mean_score = w_sum / len(cluster_indices)
                consensus_boost = 0.65 + 0.35 * (n_matched_views / num_views)
                kept_entries.append((mean_score * consensus_boost, fused_bbox, fused_crop))

        if use_wmf:
            kept_entries.sort(key=lambda e: e[0], reverse=True)

        # 4. Construct integer label matrix: highest-confidence masks claim pixels first (no overlap overwrite)
        label_matrix = np.zeros((full_height, full_width), dtype=np.int32)
        kept_bbox_crops = []
        cell_id = 1
        for _, (by1, by2, bx1, bx2), crop in kept_entries:
            roi = label_matrix[by1:by2, bx1:bx2]
            unclaimed = crop & (roi == 0)
            if int(unclaimed.sum()) >= self.min_area:
                roi[unclaimed] = cell_id
                if return_masks:
                    kept_bbox_crops.append((by1, by2, bx1, bx2, unclaimed))
                cell_id += 1

        if not return_masks:
            return label_matrix, None

        if len(kept_bbox_crops) == 0:
            return label_matrix, np.empty((0, full_height, full_width), dtype=bool)

        kept_masks = np.zeros((len(kept_bbox_crops), full_height, full_width), dtype=bool)
        for k, (by1, by2, bx1, bx2, unclaimed) in enumerate(kept_bbox_crops):
            kept_masks[k, by1:by2, bx1:bx2] = unclaimed
        return label_matrix, kept_masks
