"""Dermatological CV candidate lesion detector, multi-colorspace feature extractor, and IoU matcher."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .dataset import estimate_background_ita
from .schema import FEATURE_COLUMNS


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union for two boxes in (x, y, w, h) format."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def non_max_suppression(
    boxes: List[Tuple[int, int, int, int]],
    scores: List[float],
    iou_threshold: float = 0.35,
) -> List[int]:
    """Return indices of kept bounding boxes after greedy NMS."""
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: List[int] = []
    while order:
        curr = order.pop(0)
        keep.append(curr)
        order = [
            idx
            for idx in order
            if compute_iou(boxes[curr], boxes[idx]) < iou_threshold
        ]
    return keep


def detect_lesion_candidates(
    image_rgb: np.ndarray,
    min_area: int = 32,
    max_area: int = 4200,
    score_threshold: float = 0.28,
) -> List[Dict[str, object]]:
    """Detect candidate acne lesion bounding boxes using skin-tone-adaptive CIELAB contrast.

    Uses a multi-scale bandpass (Difference-of-Gaussians) over CIELAB erythema (`a*`)
    and luminance (`L*`) channels to suppress slow skin-shading gradients while
    highlighting compact acne lesions across Fitzpatrick skin tones.
    """
    h, w, _ = image_rgb.shape
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Local bandpass: fine lesion scale vs. medium surrounding skin neighborhood
    fine_lab = cv2.GaussianBlur(lab, (5, 5), sigmaX=1.2)
    ksize = max(45, (min(h, w) // 7) | 1)
    bg_lab = cv2.GaussianBlur(lab, (ksize, ksize), sigmaX=ksize * 0.22)

    dl = fine_lab[:, :, 0] - bg_lab[:, :, 0]
    da = fine_lab[:, :, 1] - bg_lab[:, :, 1]
    db = fine_lab[:, :, 2] - bg_lab[:, :, 2]

    # Erythema (positive da) + luminance contrast (dark blackhead or bright whitehead/pus)
    salience = (
        np.maximum(0.0, da) * 1.55
        + np.abs(dl) * 0.85
        + np.maximum(0.0, db) * 0.20
    )

    # Robust z-score normalization using MAD so threshold adapts across skin tones & lighting
    med = float(np.median(salience))
    mad = float(np.median(np.abs(salience - med)))
    robust_std = max(1.4826 * mad, 1.05)
    z_map = (salience - med) / robust_std

    # Multi-level thresholding captures both strong inflammatory lesions and subtle comedones
    binary_high = (z_map > 3.9).astype(np.uint8) * 255
    binary_low = (z_map > 2.75).astype(np.uint8) * 255

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    candidates: List[Tuple[int, int, int, int]] = []
    raw_scores: List[float] = []

    for mask_raw in (binary_low, binary_high):
        mask = cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 6 or bh < 6:
                continue

            # Filter hair strands and elongated edge artifacts
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if aspect > 2.2:
                continue

            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / hull_area if hull_area > 0 else 0.0
            if solidity < 0.62:
                continue

            perim = float(cv2.arcLength(cnt, True))
            circularity = (4.0 * math.pi * area) / (perim * perim) if perim > 0 else 0.0
            if circularity < 0.34:
                continue

            # Peak salience z-score inside bounding box
            roi_z = z_map[by : by + bh, bx : bx + bw]
            peak_z = float(np.percentile(roi_z, 90))
            mean_z = float(np.mean(roi_z))
            det_score = float(1.0 / (1.0 + math.exp(-0.65 * (peak_z - 3.8))))
            if mean_z < 1.9 or det_score < score_threshold:
                continue

            # Slight padding to align tightly with lesion halo
            pad = max(1, int(round(0.10 * max(bw, bh))))
            px0 = max(0, bx - pad)
            py0 = max(0, by - pad)
            px1 = min(w, bx + bw + pad)
            py1 = min(h, by + bh + pad)
            candidates.append((px0, py0, px1 - px0, py1 - py0))
            raw_scores.append(det_score)

    keep_indices = non_max_suppression(candidates, raw_scores, iou_threshold=0.35)
    results = [
        {"bbox": candidates[i], "detector_score": round(raw_scores[i], 4)}
        for i in keep_indices
    ]
    results.sort(key=lambda r: r["detector_score"], reverse=True)
    return results


def extract_lesion_features(
    image_rgb: np.ndarray,
    bbox: Tuple[int, int, int, int],
    bg_ita_cache: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """Extract 28 dermatological color, contrast, radial-core, and morphology features."""
    h_img, w_img, _ = image_rgb.shape
    x, y, bw, bh = [int(v) for v in bbox]
    x = max(0, min(x, w_img - 2))
    y = max(0, min(y, h_img - 2))
    bw = max(2, min(bw, w_img - x))
    bh = max(2, min(bh, h_img - y))

    if bg_ita_cache is None:
        bg_ita_deg, bg_lab_l = estimate_background_ita(image_rgb)
    else:
        bg_ita_deg, bg_lab_l = bg_ita_cache

    # Expand ROI to include surrounding healthy perilesional skin ring
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    rx = max(bw / 2.0, 2.0)
    ry = max(bh / 2.0, 2.0)

    pad_x = int(math.ceil(rx * 1.1)) + 4
    pad_y = int(math.ceil(ry * 1.1)) + 4
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w_img, x + bw + pad_x)
    y1 = min(h_img, y + bh + pad_y)

    roi_rgb = image_rgb[y0:y1, x0:x1]
    roi_lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    roi_hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    roi_gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Scale OpenCV Lab to standard ranges: L in [0, 100], a/b in [-128, 127]
    l_map = roi_lab[:, :, 0] * (100.0 / 255.0)
    a_map = roi_lab[:, :, 1] - 128.0
    b_map = roi_lab[:, :, 2] - 128.0

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    r_norm = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)

    lesion_mask = r_norm <= 0.95
    core_mask = r_norm <= 0.42
    rim_mask = (r_norm > 0.45) & (r_norm <= 0.95)
    ring_mask = (r_norm >= 1.25) & (r_norm <= 1.95)

    # Fallbacks for very small boxes
    if not np.any(lesion_mask):
        lesion_mask = np.ones_like(r_norm, dtype=bool)
    if not np.any(core_mask):
        core_mask = lesion_mask
    if not np.any(rim_mask):
        rim_mask = lesion_mask
    if not np.any(ring_mask):
        ring_mask = ~lesion_mask if np.any(~lesion_mask) else lesion_mask

    l_les = l_map[lesion_mask]
    a_les = a_map[lesion_mask]
    b_les = b_map[lesion_mask]

    l_ring_med = float(np.median(l_map[ring_mask]))
    a_ring_med = float(np.median(a_map[ring_mask]))
    b_ring_med = float(np.median(b_map[ring_mask]))

    l_core_mean = float(np.mean(l_map[core_mask]))
    a_core_mean = float(np.mean(a_map[core_mask]))
    b_core_mean = float(np.mean(b_map[core_mask]))

    l_rim_mean = float(np.mean(l_map[rim_mask]))
    a_rim_mean = float(np.mean(a_map[rim_mask]))
    b_rim_mean = float(np.mean(b_map[rim_mask]))

    hsv_h = roi_hsv[:, :, 0][lesion_mask]
    hsv_s = roi_hsv[:, :, 1][lesion_mask]
    hsv_v = roi_hsv[:, :, 2][lesion_mask]

    # Radial & edge sharpness features inside bounding box
    bx0, by0 = x - x0, y - y0
    box_gray = roi_gray[by0 : by0 + bh, bx0 : bx0 + bw]
    lap = cv2.Laplacian(box_gray, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(box_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(box_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    bbox_area = float(bw * bh)
    equiv_diameter = float(math.sqrt(4.0 * bbox_area / math.pi))
    aspect_ratio = float(max(bw, bh) / max(1, min(bw, bh)))

    # Circularity proxy from thresholded lesion salience inside ROI
    diff_map = np.abs(a_map - a_ring_med) + 0.6 * np.abs(l_map - l_ring_med)
    les_thresh = float(np.percentile(diff_map[lesion_mask], 35))
    seg_mask = ((diff_map >= les_thresh) & (r_norm <= 1.15)).astype(np.uint8)
    contours, _ = cv2.findContours(seg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        c_area = float(cv2.contourArea(largest))
        c_perim = float(cv2.arcLength(largest, True))
        hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
        circularity = (4.0 * math.pi * c_area) / (c_perim * c_perim) if c_perim > 0 else 0.75
        solidity_proxy = c_area / hull_area if hull_area > 0 else 0.85
    else:
        circularity = 0.75
        solidity_proxy = 0.85

    delta_l = float(np.mean(l_les)) - l_ring_med
    delta_a = float(np.mean(a_les)) - a_ring_med
    delta_b = float(np.mean(b_les)) - b_ring_med

    features: Dict[str, float] = {
        "lab_l_mean": float(np.mean(l_les)),
        "lab_a_mean": float(np.mean(a_les)),
        "lab_b_mean": float(np.mean(b_les)),
        "lab_l_std": float(np.std(l_les)),
        "lab_a_std": float(np.std(a_les)),
        "lab_b_std": float(np.std(b_les)),
        "hsv_h_mean": float(np.mean(hsv_h)),
        "hsv_s_mean": float(np.mean(hsv_s)),
        "hsv_v_mean": float(np.mean(hsv_v)),
        "delta_l": delta_l,
        "delta_a": delta_a,
        "delta_b": delta_b,
        "erythema_index": delta_a - 0.35 * delta_l,
        "center_to_rim_l_ratio": float((l_core_mean + 1.0) / (l_rim_mean + 1.0)),
        "center_to_rim_b_ratio": float((b_core_mean + 128.0) / (b_rim_mean + 128.0)),
        "center_to_rim_a_ratio": float((a_core_mean + 128.0) / (a_rim_mean + 128.0)),
        "core_peak_l_diff": float(np.percentile(l_map[core_mask], 90) - l_rim_mean),
        "core_dark_l_diff": float(l_rim_mean - np.percentile(l_map[core_mask], 10)),
        "bbox_area": bbox_area,
        "equiv_diameter": equiv_diameter,
        "aspect_ratio": aspect_ratio,
        "circularity": float(np.clip(circularity, 0.0, 1.2)),
        "solidity_proxy": float(np.clip(solidity_proxy, 0.0, 1.0)),
        "radial_gradient_mean": float(np.mean(grad_mag)),
        "laplacian_var": float(np.var(lap)),
        "edge_sharpness": float(np.percentile(grad_mag, 90)),
        "bg_ita_deg": float(bg_ita_deg),
        "bg_lab_l": float(bg_lab_l),
    }
    return {col: round(float(features[col]), 5) for col in FEATURE_COLUMNS}


def extract_lesion_patch(
    image_rgb: np.ndarray,
    bbox: Tuple[int, int, int, int],
    patch_size: int = 32,
) -> np.ndarray:
    """Extract a context-padded RGB crop resized to `(patch_size, patch_size, 3)`."""
    h_img, w_img, _ = image_rgb.shape
    x, y, bw, bh = [int(v) for v in bbox]
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    side = max(bw, bh) * 1.45
    half = side / 2.0

    x0 = max(0, int(round(cx - half)))
    y0 = max(0, int(round(cy - half)))
    x1 = min(w_img, int(round(cx + half)))
    y1 = min(h_img, int(round(cy + half)))

    if x1 <= x0 or y1 <= y0:
        return np.zeros((patch_size, patch_size, 3), dtype=np.uint8)

    crop = image_rgb[y0:y1, x0:x1]
    return cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_AREA)


def match_detections_to_ground_truth(
    pred_boxes: Sequence[Tuple[int, int, int, int]],
    gt_boxes: Sequence[Tuple[int, int, int, int]],
    iou_threshold: float = 0.4,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Greedily match predicted boxes to ground-truth boxes by descending IoU.

    Returns:
      - matched pairs: list of `(pred_idx, gt_idx, iou)`
      - unmatched_pred_indices
      - unmatched_gt_indices
    """
    if not pred_boxes or not gt_boxes:
        return [], list(range(len(pred_boxes))), list(range(len(gt_boxes)))

    pairs: List[Tuple[float, int, int]] = []
    for pi, pb in enumerate(pred_boxes):
        for gi, gb in enumerate(gt_boxes):
            iou = compute_iou(pb, gb)
            if iou >= iou_threshold:
                pairs.append((iou, pi, gi))

    pairs.sort(reverse=True, key=lambda t: t[0])
    used_pred = set()
    used_gt = set()
    matches: List[Tuple[int, int, float]] = []

    for iou, pi, gi in pairs:
        if pi not in used_pred and gi not in used_gt:
            used_pred.add(pi)
            used_gt.add(gi)
            matches.append((pi, gi, iou))

    unmatched_pred = [i for i in range(len(pred_boxes)) if i not in used_pred]
    unmatched_gt = [i for i in range(len(gt_boxes)) if i not in used_gt]
    return matches, unmatched_pred, unmatched_gt
