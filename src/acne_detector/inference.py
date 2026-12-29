"""End-to-end inference, annotation rendering, and clinical summary reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd

from .cnn_model import TorchPatchClassifier
from .dataset import estimate_background_ita
from .features import (
    detect_lesion_candidates,
    extract_lesion_features,
    extract_lesion_patch,
)
from .schema import (
    FEATURE_COLUMNS,
    LESION_CLASSES,
    LESION_COLORS_RGB,
    compute_clinical_severity,
    ita_to_fitzpatrick_group,
)


def render_annotated_image(
    image_rgb: np.ndarray,
    detections: List[Dict[str, Any]],
) -> np.ndarray:
    """Draw color-coded lesion bounding boxes and confidence labels onto an RGB image."""
    annotated = image_rgb.copy()
    for det in detections:
        x, y, w, h = [int(v) for v in det["bbox"]]
        cls_name = str(det["lesion_class"])
        conf = float(det["confidence"])
        color = LESION_COLORS_RGB.get(cls_name, (255, 255, 255))

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label = f"{cls_name[:3].upper()} {conf:.0%}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        ty = max(th + 4, y - 3)
        cv2.rectangle(
            annotated,
            (x, ty - th - 4),
            (min(annotated.shape[1] - 1, x + tw + 4), ty + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x + 2, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )
    return annotated


class AcneAnalyzer:
    """Loads trained tabular + CNN models and analyzes skin images end-to-end."""

    def __init__(
        self,
        bundle: Dict[str, Any],
        cnn_model: Optional[TorchPatchClassifier] = None,
    ) -> None:
        self.bundle = bundle
        self.tabular_model = bundle["tabular_pipeline"]
        self.proposal_verifier = bundle.get("proposal_verifier")
        self.verifier_threshold = float(bundle.get("verifier_threshold", 0.50))
        self.cnn_model = cnn_model
        self.blend_cnn_weight = float(bundle.get("blend_cnn_weight", 0.25))
        self.lesion_classes: List[str] = list(bundle.get("lesion_classes", LESION_CLASSES))
        self.feature_columns: List[str] = list(bundle.get("feature_columns", FEATURE_COLUMNS))

    @classmethod
    def from_artifacts(cls, artifacts_dir: str | Path) -> "AcneAnalyzer":
        art_path = Path(artifacts_dir)
        bundle_path = art_path / "model_bundle.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {bundle_path}")
        bundle = joblib.load(bundle_path)

        cnn_model: Optional[TorchPatchClassifier] = None
        cnn_file = bundle.get("cnn_weights_filename")
        if cnn_file and (art_path / cnn_file).exists():
            cnn_model = TorchPatchClassifier(num_classes=len(bundle.get("lesion_classes", LESION_CLASSES)))
            cnn_model.load_weights(str(art_path / cnn_file))

        return cls(bundle=bundle, cnn_model=cnn_model)

    def analyze_rgb(
        self,
        image_rgb: np.ndarray,
        score_threshold: float = 0.28,
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        """Run detection, classification, and severity grading on an RGB numpy image."""
        ita_deg, bg_l = estimate_background_ita(image_rgb)
        fitz_group = ita_to_fitzpatrick_group(ita_deg)

        candidates = detect_lesion_candidates(image_rgb, score_threshold=score_threshold)
        detections: List[Dict[str, Any]] = []
        counts = {c: 0 for c in self.lesion_classes}

        if candidates:
            boxes = [tuple(c["bbox"]) for c in candidates]
            feat_dicts = [extract_lesion_features(image_rgb, b, bg_ita_cache=(ita_deg, bg_l)) for b in boxes]
            feat_df = pd.DataFrame(feat_dicts, columns=self.feature_columns)

            if self.proposal_verifier is not None:
                lesion_probs = self.proposal_verifier.predict_proba(feat_df)[:, 1]
                keep_indices = [i for i, p in enumerate(lesion_probs) if float(p) >= self.verifier_threshold]
                candidates = [candidates[i] for i in keep_indices]
                boxes = [boxes[i] for i in keep_indices]
                feat_dicts = [feat_dicts[i] for i in keep_indices]
                feat_df = feat_df.iloc[keep_indices].reset_index(drop=True)

        if candidates:
            tab_probs = self.tabular_model.predict_proba(feat_df)

            if self.cnn_model is not None and self.blend_cnn_weight > 0.0:
                patches = np.stack([extract_lesion_patch(image_rgb, b, 32) for b in boxes], axis=0)
                cnn_probs = self.cnn_model.predict_proba(patches)
                probs = (1.0 - self.blend_cnn_weight) * tab_probs + self.blend_cnn_weight * cnn_probs
            else:
                probs = tab_probs

            for idx, (cand, feat, prob_vec) in enumerate(zip(candidates, feat_dicts, probs), start=1):
                pred_idx = int(np.argmax(prob_vec))
                cls_name = self.lesion_classes[pred_idx]
                conf = float(prob_vec[pred_idx])
                counts[cls_name] += 1

                detections.append(
                    {
                        "lesion_id": idx,
                        "bbox": [int(v) for v in cand["bbox"]],
                        "lesion_class": cls_name,
                        "confidence": round(conf, 4),
                        "detector_score": float(cand["detector_score"]),
                        "probabilities": {
                            c: round(float(prob_vec[i]), 4)
                            for i, c in enumerate(self.lesion_classes)
                        },
                        "key_biomarkers": {
                            "equiv_diameter_px": round(float(feat["equiv_diameter"]), 2),
                            "erythema_index": round(float(feat["erythema_index"]), 2),
                            "delta_a": round(float(feat["delta_a"]), 2),
                            "core_peak_l_diff": round(float(feat["core_peak_l_diff"]), 2),
                            "circularity": round(float(feat["circularity"]), 3),
                        },
                    }
                )

        severity_grade, weighted_score = compute_clinical_severity(counts)
        annotated_rgb = render_annotated_image(image_rgb, detections)

        report = {
            "image_shape": [int(image_rgb.shape[0]), int(image_rgb.shape[1])],
            "skin_tone": {
                "ita_deg": round(ita_deg, 2),
                "bg_lab_l": round(bg_l, 2),
                "fitzpatrick_group": fitz_group,
            },
            "total_lesions": int(len(detections)),
            "counts_by_class": counts,
            "severity_grade": severity_grade,
            "weighted_severity_score": weighted_score,
            "detections": detections,
        }
        return report, annotated_rgb

    def analyze_file(
        self,
        image_path: str | Path,
        out_annotated_path: Optional[str | Path] = None,
        score_threshold: float = 0.28,
    ) -> Dict[str, Any]:
        """Load an image file from disk, analyze it, and optionally save annotated output."""
        img_path = Path(image_path)
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Unable to load image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        report, annotated_rgb = self.analyze_rgb(rgb, score_threshold=score_threshold)
        report["input_image"] = str(img_path)

        if out_annotated_path is not None:
            out_file = Path(out_annotated_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_file), cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
            report["annotated_image"] = str(out_file)

        return report
