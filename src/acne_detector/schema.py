"""Shared dermatological taxonomy, feature schema, and clinical severity rules."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

LESION_CLASSES: Tuple[str, ...] = ("comedone", "papule", "pustule", "nodule")

# Clinical GAGS-inspired weights per lesion type for severity grading
LESION_WEIGHTS: Dict[str, float] = {
    "comedone": 1.0,
    "papule": 2.0,
    "pustule": 3.0,
    "nodule": 4.5,
}

SEVERITY_GRADES: Tuple[str, ...] = ("Clear", "Mild", "Moderate", "Severe")

FITZPATRICK_GROUPS: Tuple[str, ...] = ("Light (I-II)", "Medium (III-IV)", "Deep (V-VI)")

# RGB colors for consistent visualization in OpenCV/Matplotlib/Web UI
LESION_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "comedone": (56, 189, 248),   # Sky blue
    "papule": (245, 158, 11),     # Amber
    "pustule": (234, 179, 8),     # Yellow-gold
    "nodule": (239, 68, 68),      # Crimson red
}

LESION_HEX_COLORS: Dict[str, str] = {
    "comedone": "#38bdf8",
    "papule": "#f59e0b",
    "pustule": "#eab308",
    "nodule": "#ef4444",
}

FEATURE_COLUMNS: Tuple[str, ...] = (
    # Lesion interior color (CIELAB + HSV + RGB)
    "lab_l_mean",
    "lab_a_mean",
    "lab_b_mean",
    "lab_l_std",
    "lab_a_std",
    "lab_b_std",
    "hsv_h_mean",
    "hsv_s_mean",
    "hsv_v_mean",
    # Contrast against perilesional healthy skin ring
    "delta_l",
    "delta_a",
    "delta_b",
    "erythema_index",
    "center_to_rim_l_ratio",
    "center_to_rim_b_ratio",
    "center_to_rim_a_ratio",
    "core_peak_l_diff",
    "core_dark_l_diff",
    # Morphology & texture
    "bbox_area",
    "equiv_diameter",
    "aspect_ratio",
    "circularity",
    "solidity_proxy",
    "radial_gradient_mean",
    "laplacian_var",
    "edge_sharpness",
    # Context skin tone
    "bg_ita_deg",
    "bg_lab_l",
)


def ita_to_fitzpatrick_group(ita_deg: float) -> str:
    """Map Individual Typology Angle (ITA, degrees) to 3 broad Fitzpatrick tone groups."""
    if ita_deg >= 28.0:
        return "Light (I-II)"
    if ita_deg >= 10.0:
        return "Medium (III-IV)"
    return "Deep (V-VI)"


def compute_clinical_severity(counts: Mapping[str, int]) -> Tuple[str, float]:
    """Compute an IGA/Hayashi-inspired clinical severity grade and weighted score.

    Rules:
    - Any nodule (>=1) or weighted score >= 20 or total lesions >= 16 -> Severe
    - Weighted score >= 9 or inflammatory lesions (papule+pustule) >= 5 -> Moderate
    - Total lesions >= 2 or weighted score >= 2 -> Mild
    - Otherwise -> Clear
    """
    c_com = int(counts.get("comedone", 0))
    c_pap = int(counts.get("papule", 0))
    c_pus = int(counts.get("pustule", 0))
    c_nod = int(counts.get("nodule", 0))

    total = c_com + c_pap + c_pus + c_nod
    inflammatory = c_pap + c_pus + c_nod
    weighted_score = (
        c_com * LESION_WEIGHTS["comedone"]
        + c_pap * LESION_WEIGHTS["papule"]
        + c_pus * LESION_WEIGHTS["pustule"]
        + c_nod * LESION_WEIGHTS["nodule"]
    )

    if c_nod >= 1 or weighted_score >= 20.0 or total >= 16:
        grade = "Severe"
    elif weighted_score >= 9.0 or inflammatory >= 5:
        grade = "Moderate"
    elif total >= 2 or weighted_score >= 2.0:
        grade = "Mild"
    else:
        grade = "Clear"

    return grade, round(float(weighted_score), 2)
