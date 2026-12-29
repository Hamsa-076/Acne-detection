"""Synthetic dermatological acne image dataset generator and real-data CSV loader.

Generates realistic multi-Fitzpatrick skin patches with pore micro-texture,
illumination gradients, benign distractors (freckles/hairs), and anatomically
distinct acne lesions (comedone, papule, pustule, nodule) with exact bounding
box annotations and image-level severity grades.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from .schema import (
    FITZPATRICK_GROUPS,
    LESION_CLASSES,
    compute_clinical_severity,
    ita_to_fitzpatrick_group,
)

# Representative base skin RGB palettes spanning Fitzpatrick I-VI
_SKIN_TONE_ANCHORS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "Light (I-II)": ((215, 174, 152), (242, 210, 190)),
    "Medium (III-IV)": ((164, 118, 86), (206, 158, 124)),
    "Deep (V-VI)": ((86, 56, 42), (138, 92, 68)),
}


def estimate_background_ita(image_rgb: np.ndarray) -> Tuple[float, float]:
    """Estimate skin Individual Typology Angle (ITA, degrees) and median L*.

    Uses robust 35th-75th percentile pixels in CIELAB to avoid skew from lesions
    or deep shadows.
    """
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan = lab[:, :, 0] * (100.0 / 255.0)
    b_chan = lab[:, :, 2] - 128.0

    # Sample middle luminance band representing healthy background skin
    q_low, q_high = np.percentile(l_chan, [30.0, 80.0])
    mask = (l_chan >= q_low) & (l_chan <= q_high)
    if not np.any(mask):
        mask = np.ones_like(l_chan, dtype=bool)

    med_l = float(np.median(l_chan[mask]))
    med_b = float(np.median(b_chan[mask]))
    denom = med_b if abs(med_b) > 1e-3 else 1e-3
    ita_rad = math.atan2(med_l - 50.0, denom)
    ita_deg = math.degrees(ita_rad)
    return float(ita_deg), float(med_l)


def _render_skin_background(
    height: int,
    width: int,
    tone_group: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render realistic textured skin background with lighting gradient and pores."""
    low_rgb, high_rgb = _SKIN_TONE_ANCHORS[tone_group]
    base_rgb = np.array(
        [rng.uniform(low_rgb[c], high_rgb[c]) for c in range(3)],
        dtype=np.float32,
    )

    # Smooth cheek/forehead lighting curvature
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx = rng.uniform(0.3 * width, 0.7 * width)
    cy = rng.uniform(0.3 * height, 0.7 * height)
    dist_norm = np.sqrt(((xx - cx) / width) ** 2 + ((yy - cy) / height) ** 2)
    illum = 1.08 - 0.24 * dist_norm
    illum += rng.uniform(-0.04, 0.04) * ((xx / width) - 0.5)

    canvas = np.clip(base_rgb[None, None, :] * illum[:, :, None], 0, 255)

    # Multi-scale skin texture & subtle micro-erythema patches (albedo-proportional)
    lum_scale = 0.55 + 0.45 * (float(np.mean(base_rgb)) / 220.0)
    low_freq = rng.normal(0.0, 3.6 * lum_scale, size=(height // 16, width // 16, 3)).astype(np.float32)
    low_freq = cv2.resize(low_freq, (width, height), interpolation=cv2.INTER_CUBIC)
    fine_grain = rng.normal(0.0, 2.2 * lum_scale, size=(height, width, 3)).astype(np.float32)
    canvas = canvas + low_freq + fine_grain

    # Subtle skin pores (tiny low-contrast dimples)
    n_pores = int(rng.integers(55, 110))
    for _ in range(n_pores):
        px = int(rng.integers(4, width - 4))
        py = int(rng.integers(4, height - 4))
        pr = int(rng.integers(1, 3))
        cv2.circle(
            canvas,
            (px, py),
            pr,
            tuple(float(v) for v in np.clip(base_rgb * 0.91, 0, 255)),
            -1,
            lineType=cv2.LINE_AA,
        )

    # Optional benign distractors: light freckles or fine hair strands
    n_freckles = int(rng.integers(0, 5))
    for _ in range(n_freckles):
        fx = int(rng.integers(12, width - 12))
        fy = int(rng.integers(12, height - 12))
        fr = float(rng.uniform(2.0, 3.8))
        patch_r = int(math.ceil(fr * 2))
        y0, y1 = max(0, fy - patch_r), min(height, fy + patch_r + 1)
        x0, x1 = max(0, fx - patch_r), min(width, fx + patch_r + 1)
        py, px = np.mgrid[y0:y1, x0:x1]
        d = np.sqrt((px - fx) ** 2 + (py - fy) ** 2)
        alpha = np.exp(-0.5 * (d / (fr * 0.65)) ** 2) * rng.uniform(0.18, 0.30)
        freckle_color = base_rgb * np.array([0.82, 0.74, 0.66], dtype=np.float32)
        canvas[y0:y1, x0:x1] = (
            canvas[y0:y1, x0:x1] * (1.0 - alpha[:, :, None])
            + freckle_color[None, None, :] * alpha[:, :, None]
        )

    if rng.random() < 0.45:
        n_hairs = int(rng.integers(1, 4))
        for _ in range(n_hairs):
            x1 = int(rng.integers(0, width))
            y1 = int(rng.integers(0, height))
            angle = rng.uniform(0, 2 * math.pi)
            length = rng.uniform(18, 42)
            x2 = int(np.clip(x1 + math.cos(angle) * length, 0, width - 1))
            y2 = int(np.clip(y1 + math.sin(angle) * length, 0, height - 1))
            hair_col = tuple(float(v) for v in np.clip(base_rgb * 0.55, 10, 255))
            cv2.line(canvas, (x1, y1), (x2, y2), hair_col, 1, lineType=cv2.LINE_AA)

    canvas = cv2.GaussianBlur(canvas.astype(np.float32), (3, 3), 0.5)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _blend_elliptical_lesion(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_rad: float,
    lesion_class: str,
    rng: np.random.Generator,
) -> Tuple[int, int, int, int]:
    """Render an anatomically realistic lesion onto canvas and return (x, y, w, h)."""
    h, w, _ = canvas.shape
    pad = int(math.ceil(max(rx, ry) * 1.45)) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad + 1))
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad + 1))

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    u = dx * cos_a + dy * sin_a
    v = -dx * sin_a + dy * cos_a
    r_norm = np.sqrt((u / max(rx, 1.0)) ** 2 + (v / max(ry, 1.0)) ** 2)

    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    local_skin = np.median(roi, axis=(0, 1))
    # Darker skin shows deeper brownish-crimson erythema; light skin shows bright pink-red
    skin_lum = float(np.mean(local_skin)) / 255.0

    if lesion_class == "comedone":
        is_blackhead = rng.random() < 0.52
        halo_alpha = np.exp(-((r_norm / 0.95) ** 2) * 1.8) * 0.25
        halo_col = local_skin * np.array([1.02, 0.88, 0.86], dtype=np.float32)
        roi = roi * (1.0 - halo_alpha[:, :, None]) + halo_col[None, None, :] * halo_alpha[:, :, None]

        core_alpha = np.exp(-((r_norm / 0.52) ** 2) * 2.6) * rng.uniform(0.72, 0.90)
        if is_blackhead:
            # Open comedone: dark oxidized melanin/keratin plug
            core_col = np.clip(local_skin * np.array([0.36, 0.30, 0.27]), 18, 125)
        else:
            # Closed comedone: pale keratin-filled bump
            core_col = np.clip(local_skin * 1.18 + np.array([28.0, 26.0, 20.0]), 135, 250)
        roi = roi * (1.0 - core_alpha[:, :, None]) + core_col[None, None, :] * core_alpha[:, :, None]

    elif lesion_class == "papule":
        # Uniform erythematous dome without central pus
        alpha = np.exp(-((r_norm / 0.85) ** 2) * 1.9) * rng.uniform(0.68, 0.86)
        red_shift = np.array([205.0, 82.0, 78.0]) * (0.55 + 0.45 * skin_lum)
        papule_col = 0.30 * local_skin + 0.70 * red_shift
        # Subtle central specular highlight on dome
        dome = np.exp(-((r_norm / 0.45) ** 2) * 2.5) * 0.14
        papule_img = papule_col[None, None, :] + dome[:, :, None] * 28.0
        roi = roi * (1.0 - alpha[:, :, None]) + np.clip(papule_img, 0, 255) * alpha[:, :, None]

    elif lesion_class == "pustule":
        # Distinct red inflammatory ring + yellow-white central purulent core
        halo_alpha = np.exp(-((r_norm / 0.92) ** 2) * 1.6) * rng.uniform(0.68, 0.84)
        halo_col = 0.25 * local_skin + 0.75 * np.array([212.0, 74.0, 70.0]) * (0.55 + 0.45 * skin_lum)
        roi = roi * (1.0 - halo_alpha[:, :, None]) + halo_col[None, None, :] * halo_alpha[:, :, None]

        pus_alpha = np.exp(-((r_norm / 0.42) ** 2) * 3.0) * rng.uniform(0.82, 0.95)
        pus_col = np.array([244.0, 236.0, 186.0], dtype=np.float32) - rng.uniform(0, 12, size=3)
        roi = roi * (1.0 - pus_alpha[:, :, None]) + pus_col[None, None, :] * pus_alpha[:, :, None]

    elif lesion_class == "nodule":
        # Large, deep violaceous/dark-crimson inflamed swelling
        outer_alpha = np.exp(-((r_norm / 1.05) ** 2) * 1.35) * rng.uniform(0.72, 0.88)
        outer_col = 0.22 * local_skin + 0.78 * np.array([158.0, 44.0, 54.0]) * (0.52 + 0.48 * skin_lum)
        roi = roi * (1.0 - outer_alpha[:, :, None]) + outer_col[None, None, :] * outer_alpha[:, :, None]

        deep_alpha = np.exp(-((r_norm / 0.58) ** 2) * 1.8) * rng.uniform(0.55, 0.75)
        deep_col = np.clip(outer_col * np.array([0.74, 0.58, 0.64]), 20, 180)
        roi = roi * (1.0 - deep_alpha[:, :, None]) + deep_col[None, None, :] * deep_alpha[:, :, None]

    else:
        raise ValueError(f"Unknown lesion class: {lesion_class}")

    # Subtle micro-noise inside lesion so edges aren't sterile synthetic gradients
    roi += rng.normal(0.0, 1.8, size=roi.shape).astype(np.float32)
    canvas[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

    # Tight bounding box around the visually prominent extent (r_norm <= 1.05)
    cos_abs = abs(cos_a)
    sin_abs = abs(sin_a)
    half_w = math.hypot(rx * cos_abs, ry * sin_abs) * 1.05
    half_h = math.hypot(rx * sin_abs, ry * cos_abs) * 1.05
    bx0 = max(0, int(round(cx - half_w)))
    by0 = max(0, int(round(cy - half_h)))
    bx1 = min(w, int(round(cx + half_w)))
    by1 = min(h, int(round(cy + half_h)))
    return bx0, by0, max(4, bx1 - bx0), max(4, by1 - by0)


def _sample_lesion_radii(lesion_class: str, rng: np.random.Generator) -> Tuple[float, float]:
    """Sample anatomically plausible semi-axes (rx, ry) in pixels for 384x384 skin images."""
    ranges = {
        "comedone": (5.2, 8.8),
        "papule": (6.8, 12.2),
        "pustule": (8.0, 14.0),
        "nodule": (13.5, 22.0),
    }
    lo, hi = ranges[lesion_class]
    base = float(rng.uniform(lo, hi))
    aspect = float(rng.uniform(0.82, 1.22))
    return base, base * aspect


def generate_synthetic_dataset(
    out_dir: str | Path,
    n_images: int = 180,
    image_size: int = 384,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic dermatological skin images + bounding box annotations.

    Produces balanced representation across Fitzpatrick skin-tone groups and
    acne severity profiles, saving:
      - `<out_dir>/images/<image_id>.png`
      - `<out_dir>/annotations.csv` (one row per ground-truth lesion box)
      - `<out_dir>/images_metadata.csv` (one row per image, including Clear images)
    """
    out_path = Path(out_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # Target severity mix so Clear, Mild, Moderate, Severe are all represented
    severity_profiles = [
        ("Clear", 0.12),
        ("Mild", 0.34),
        ("Moderate", 0.34),
        ("Severe", 0.20),
    ]
    profile_names = [p[0] for p in severity_profiles]
    profile_probs = [p[1] for p in severity_profiles]

    annotation_rows: List[Dict[str, object]] = []
    image_rows: List[Dict[str, object]] = []

    for idx in range(n_images):
        image_id = f"acne_{idx:04d}"
        tone_group = FITZPATRICK_GROUPS[idx % len(FITZPATRICK_GROUPS)]
        profile = str(rng.choice(profile_names, p=profile_probs))

        canvas = _render_skin_background(image_size, image_size, tone_group, rng)

        # Sample lesions matching the target severity profile
        lesions_to_place: List[str] = []
        if profile == "Clear":
            n_com = int(rng.integers(0, 2))
            lesions_to_place = ["comedone"] * n_com
        elif profile == "Mild":
            n_total = int(rng.integers(3, 7))
            lesions_to_place = list(
                rng.choice(["comedone", "papule", "pustule"], size=n_total, p=[0.62, 0.30, 0.08])
            )
        elif profile == "Moderate":
            n_total = int(rng.integers(6, 12))
            lesions_to_place = list(
                rng.choice(["comedone", "papule", "pustule"], size=n_total, p=[0.30, 0.40, 0.30])
            )
        else:  # Severe
            n_nod = int(rng.integers(1, 4))
            n_other = int(rng.integers(6, 12))
            others = list(
                rng.choice(["comedone", "papule", "pustule"], size=n_other, p=[0.18, 0.42, 0.40])
            )
            lesions_to_place = ["nodule"] * n_nod + others

        placed_centers: List[Tuple[float, float, float]] = []
        counts = {cls_name: 0 for cls_name in LESION_CLASSES}
        margin = 28

        lesion_idx = 0
        for lesion_cls in lesions_to_place:
            rx, ry = _sample_lesion_radii(lesion_cls, rng)
            r_max = max(rx, ry)

            # Rejection-sample non-overlapping lesion locations
            placed = False
            for _ in range(45):
                cx = float(rng.uniform(margin + r_max, image_size - margin - r_max))
                cy = float(rng.uniform(margin + r_max, image_size - margin - r_max))
                if all(
                    math.hypot(cx - ox, cy - oy) > (r_max + orad + 10.0)
                    for ox, oy, orad in placed_centers
                ):
                    placed = True
                    break
            if not placed:
                continue

            angle_rad = float(rng.uniform(0, math.pi))
            bx, by, bw, bh = _render_and_record(
                canvas, cx, cy, rx, ry, angle_rad, lesion_cls, rng
            )
            placed_centers.append((cx, cy, r_max))
            counts[lesion_cls] += 1
            lesion_idx += 1

            annotation_rows.append(
                {
                    "image_id": image_id,
                    "image_path": f"images/{image_id}.png",
                    "lesion_id": f"{image_id}_L{lesion_idx:02d}",
                    "lesion_class": lesion_cls,
                    "x": bx,
                    "y": by,
                    "w": bw,
                    "h": bh,
                }
            )

        ita_deg, bg_l = estimate_background_ita(canvas)
        inferred_group = ita_to_fitzpatrick_group(ita_deg)
        sev_grade, weighted_score = compute_clinical_severity(counts)

        # Update annotation rows for this image with image-level tone & severity
        for row in annotation_rows:
            if row["image_id"] == image_id and "fitzpatrick_group" not in row:
                row["fitzpatrick_group"] = inferred_group
                row["target_tone_group"] = tone_group
                row["ita_deg"] = round(ita_deg, 2)
                row["severity_grade"] = sev_grade
                row["weighted_score"] = weighted_score

        img_file = img_dir / f"{image_id}.png"
        cv2.imwrite(str(img_file), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

        image_rows.append(
            {
                "image_id": image_id,
                "image_path": f"images/{image_id}.png",
                "fitzpatrick_group": inferred_group,
                "target_tone_group": tone_group,
                "ita_deg": round(ita_deg, 2),
                "bg_lab_l": round(bg_l, 2),
                "total_lesions": sum(counts.values()),
                "comedone_count": counts["comedone"],
                "papule_count": counts["papule"],
                "pustule_count": counts["pustule"],
                "nodule_count": counts["nodule"],
                "severity_grade": sev_grade,
                "weighted_score": weighted_score,
            }
        )

    ann_df = pd.DataFrame(annotation_rows)
    meta_df = pd.DataFrame(image_rows)

    ann_df.to_csv(out_path / "annotations.csv", index=False)
    meta_df.to_csv(out_path / "images_metadata.csv", index=False)
    return meta_df, ann_df


def _render_and_record(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_rad: float,
    lesion_cls: str,
    rng: np.random.Generator,
) -> Tuple[int, int, int, int]:
    return _blend_elliptical_lesion(canvas, cx, cy, rx, ry, angle_rad, lesion_cls, rng)


def load_dataset_tables(data_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load `images_metadata.csv` and `annotations.csv` from a dataset directory."""
    root = Path(data_dir)
    ann_path = root / "annotations.csv"
    meta_path = root / "images_metadata.csv"

    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotations.csv in {root}")

    ann_df = pd.read_csv(ann_path)
    required_ann = {"image_id", "image_path", "lesion_class", "x", "y", "w", "h"}
    missing = required_ann - set(ann_df.columns)
    if missing:
        raise ValueError(f"annotations.csv missing required columns: {sorted(missing)}")

    if meta_path.exists():
        meta_df = pd.read_csv(meta_path)
    else:
        # Derive minimal metadata if user provided only annotations.csv
        rows: List[Dict[str, object]] = []
        for image_id, grp in ann_df.groupby("image_id"):
            counts = {c: int((grp["lesion_class"] == c).sum()) for c in LESION_CLASSES}
            sev, score = compute_clinical_severity(counts)
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": str(grp["image_path"].iloc[0]),
                    "fitzpatrick_group": (
                        str(grp["fitzpatrick_group"].iloc[0])
                        if "fitzpatrick_group" in grp.columns
                        else "Medium (III-IV)"
                    ),
                    "total_lesions": int(len(grp)),
                    "comedone_count": counts["comedone"],
                    "papule_count": counts["papule"],
                    "pustule_count": counts["pustule"],
                    "nodule_count": counts["nodule"],
                    "severity_grade": sev,
                    "weighted_score": score,
                }
            )
        meta_df = pd.DataFrame(rows)

    return meta_df, ann_df
