"""Flask web dashboard for Automated Acne Detection, Classification & Fairness Auditing."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

from .inference import AcneAnalyzer
from .schema import LESION_CLASSES, LESION_HEX_COLORS


def _encode_rgb_data_uri(image_rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _list_sample_images(data_dir: Path, limit: int = 12) -> List[Dict[str, Any]]:
    meta_path = data_dir / "images_metadata.csv"
    img_dir = data_dir / "images"
    samples: List[Dict[str, Any]] = []
    if meta_path.exists():
        df = pd.read_csv(meta_path)
        # Pick diverse samples across severity & Fitzpatrick groups
        sampled_rows = []
        for sev in ("Mild", "Moderate", "Severe", "Clear"):
            sub = df[df["severity_grade"] == sev]
            if len(sub):
                sampled_rows.append(sub.head(3))
        picked = pd.concat(sampled_rows, ignore_index=True).head(limit) if sampled_rows else df.head(limit)
        for _, row in picked.iterrows():
            rel = str(row["image_path"])
            if (data_dir / rel).exists():
                samples.append(
                    {
                        "image_id": str(row["image_id"]),
                        "filename": Path(rel).name,
                        "severity_grade": str(row["severity_grade"]),
                        "fitzpatrick_group": str(row["fitzpatrick_group"]),
                        "total_lesions": int(row["total_lesions"]),
                    }
                )
    elif img_dir.exists():
        for p in sorted(img_dir.glob("*.png"))[:limit]:
            samples.append(
                {
                    "image_id": p.stem,
                    "filename": p.name,
                    "severity_grade": "Unknown",
                    "fitzpatrick_group": "Unknown",
                    "total_lesions": None,
                }
            )
    return samples


def create_app(
    artifacts_dir: str | Path = "artifacts",
    data_dir: str | Path = "data/synthetic",
) -> Flask:
    art_path = Path(artifacts_dir).resolve()
    data_path = Path(data_dir).resolve()

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

    def _load_report() -> Optional[Dict[str, Any]]:
        rep_path = art_path / "metrics_report.json"
        if not rep_path.exists():
            return None
        with open(rep_path, "r", encoding="utf-8") as fp:
            return json.load(fp)

    def _get_analyzer() -> AcneAnalyzer:
        return AcneAnalyzer.from_artifacts(art_path)

    @app.get("/")
    def index() -> str:
        report = _load_report()
        samples = _list_sample_images(data_path)
        return render_template(
            "index.html",
            report=report,
            samples=samples,
            lesion_classes=LESION_CLASSES,
            lesion_colors=LESION_HEX_COLORS,
            has_plots=(art_path / "evaluation_plots.png").exists(),
        )

    @app.get("/api/metrics")
    def api_metrics():
        report = _load_report()
        if report is None:
            return jsonify({"error": "metrics_report.json not found. Run training first."}), 404
        return jsonify(report)

    @app.get("/artifacts/<path:filename>")
    def serve_artifact(filename: str):
        return send_from_directory(art_path, filename)

    @app.get("/samples/<path:filename>")
    def serve_sample(filename: str):
        return send_from_directory(data_path / "images", filename)

    @app.post("/api/analyze")
    def api_analyze():
        threshold = float(request.form.get("threshold", 0.28))
        threshold = float(np.clip(threshold, 0.05, 0.90))

        rgb: Optional[np.ndarray] = None
        source_name = "uploaded_image"

        if "image" in request.files and request.files["image"].filename:
            file_storage = request.files["image"]
            source_name = file_storage.filename
            raw_bytes = np.frombuffer(file_storage.read(), dtype=np.uint8)
            bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if bgr is None:
                return jsonify({"error": "Could not decode uploaded image."}), 400
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            sample_name = request.form.get("sample_filename") or (
                request.json.get("sample_filename") if request.is_json else None
            )
            if sample_name:
                safe_name = Path(sample_name).name
                sample_path = data_path / "images" / safe_name
                if not sample_path.exists():
                    return jsonify({"error": f"Sample not found: {safe_name}"}), 404
                bgr = cv2.imread(str(sample_path))
                if bgr is None:
                    return jsonify({"error": f"Unable to read sample: {safe_name}"}), 400
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                source_name = safe_name

        if rgb is None:
            return jsonify({"error": "Provide an image file or sample_filename."}), 400

        # Resize very large user photos cleanly while keeping aspect ratio
        max_dim = 768
        h, w, _ = rgb.shape
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        try:
            analyzer = _get_analyzer()
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 500

        report, annotated_rgb = analyzer.analyze_rgb(rgb, score_threshold=threshold)
        report["source_name"] = source_name
        report["original_data_uri"] = _encode_rgb_data_uri(rgb)
        report["annotated_data_uri"] = _encode_rgb_data_uri(annotated_rgb)
        return jsonify(report)

    return app
