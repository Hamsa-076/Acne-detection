"""Unit and integration tests for the Automated Acne Detection & Classification System."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from acne_detector.dataset import generate_synthetic_dataset  # noqa: E402
from acne_detector.features import (  # noqa: E402
    compute_iou,
    detect_lesion_candidates,
    extract_lesion_features,
    match_detections_to_ground_truth,
)
from acne_detector.inference import AcneAnalyzer  # noqa: E402
from acne_detector.pipeline import train_and_evaluate  # noqa: E402
from acne_detector.schema import FEATURE_COLUMNS, LESION_CLASSES, compute_clinical_severity  # noqa: E402
from acne_detector.web import create_app  # noqa: E402


class TestAcneDetector(unittest.TestCase):
    def test_clinical_severity_rules(self) -> None:
        self.assertEqual(compute_clinical_severity({"comedone": 0, "papule": 0, "pustule": 0, "nodule": 0})[0], "Clear")
        self.assertEqual(compute_clinical_severity({"comedone": 4, "papule": 1, "pustule": 0, "nodule": 0})[0], "Mild")
        self.assertEqual(compute_clinical_severity({"comedone": 2, "papule": 4, "pustule": 1, "nodule": 0})[0], "Moderate")
        self.assertEqual(compute_clinical_severity({"comedone": 1, "papule": 0, "pustule": 0, "nodule": 1})[0], "Severe")

    def test_iou_and_matching(self) -> None:
        self.assertAlmostEqual(compute_iou((10, 10, 20, 20), (10, 10, 20, 20)), 1.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (50, 50, 10, 10)), 0.0)
        matches, un_pred, un_gt = match_detections_to_ground_truth(
            [(10, 10, 20, 20), (100, 100, 12, 12)],
            [(11, 11, 20, 20), (200, 200, 15, 15)],
            iou_threshold=0.4,
        )
        self.assertEqual(len(matches), 1)
        self.assertEqual(un_pred, [1])
        self.assertEqual(un_gt, [1])

    def test_dataset_detection_features_and_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            art_dir = tmp_path / "artifacts"

            meta_df, ann_df = generate_synthetic_dataset(
                out_dir=data_dir,
                n_images=36,
                image_size=320,
                seed=7,
            )
            self.assertEqual(len(meta_df), 36)
            self.assertGreater(len(ann_df), 50)
            self.assertTrue((data_dir / "annotations.csv").exists())

            # Inspect detection + features on a non-clear image
            non_clear = meta_df[meta_df["total_lesions"] > 0].iloc[0]
            img_path = data_dir / str(non_clear["image_path"])
            rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            cands = detect_lesion_candidates(rgb)
            self.assertGreater(len(cands), 0)

            feats = extract_lesion_features(rgb, cands[0]["bbox"])
            self.assertEqual(set(feats.keys()), set(FEATURE_COLUMNS))
            self.assertTrue(all(np.isfinite(v) for v in feats.values()))

            # Train full pipeline (few CNN epochs for fast test)
            report = train_and_evaluate(
                data_dir=data_dir,
                out_dir=art_dir,
                test_size=0.25,
                n_splits=3,
                cnn_epochs=4,
                seed=7,
            )
            self.assertTrue((art_dir / "model_bundle.joblib").exists())
            self.assertTrue((art_dir / "cnn_weights.pt").exists())
            self.assertTrue((art_dir / "metrics_report.json").exists())
            self.assertTrue((art_dir / "evaluation_plots.png").exists())
            self.assertGreater(report["end_to_end_detection_and_grading"]["detection_recall"], 0.4)

            # Inference & Flask endpoints
            analyzer = AcneAnalyzer.from_artifacts(art_dir)
            out_img = tmp_path / "annotated.png"
            pred_res = analyzer.analyze_file(img_path, out_annotated_path=out_img)
            self.assertTrue(out_img.exists())
            self.assertIn(pred_res["severity_grade"], ("Clear", "Mild", "Moderate", "Severe"))
            for det in pred_res["detections"]:
                self.assertIn(det["lesion_class"], LESION_CLASSES)

            app = create_app(artifacts_dir=art_dir, data_dir=data_dir)
            client = app.test_client()
            resp_home = client.get("/")
            self.assertEqual(resp_home.status_code, 200)

            resp_metrics = client.get("/api/metrics")
            self.assertEqual(resp_metrics.status_code, 200)
            metrics_json = json.loads(resp_metrics.data.decode("utf-8"))
            self.assertIn("hybrid_lesion_test_metrics", metrics_json)

            with open(img_path, "rb") as fp:
                resp_analyze = client.post(
                    "/api/analyze",
                    data={"image": (io.BytesIO(fp.read()), "sample.png"), "threshold": "0.28"},
                    content_type="multipart/form-data",
                )
            self.assertEqual(resp_analyze.status_code, 200)
            analyze_json = json.loads(resp_analyze.data.decode("utf-8"))
            self.assertIn("annotated_data_uri", analyze_json)


if __name__ == "__main__":
    unittest.main()
