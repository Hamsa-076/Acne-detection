"""Command-line interface for the Automated Acne Detection & Classification System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .dataset import generate_synthetic_dataset
from .inference import AcneAnalyzer
from .pipeline import train_and_evaluate
from .web import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acne-detector",
        description="Automated Acne Detection, Classification, and Clinical Severity Grading CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-data", help="Generate synthetic multi-Fitzpatrick acne dataset")
    p_gen.add_argument("--n-images", type=int, default=180, help="Number of skin images to generate")
    p_gen.add_argument("--image-size", type=int, default=384, help="Square image resolution in pixels")
    p_gen.add_argument("--seed", type=int, default=42, help="Random seed")
    p_gen.add_argument("--out", default="data/synthetic", help="Output dataset directory")

    p_train = sub.add_parser("train", help="Train models, run CV + CNN + detection + fairness audit")
    p_train.add_argument("--data-dir", default="data/synthetic", help="Dataset directory containing annotations.csv")
    p_train.add_argument("--out-dir", default="artifacts", help="Directory for trained artifacts & reports")
    p_train.add_argument("--n-images", type=int, default=180, help="Auto-generate N images if data-dir lacks annotations.csv")
    p_train.add_argument("--test-size", type=float, default=0.22, help="Fraction of images held out for testing")
    p_train.add_argument("--cnn-epochs", type=int, default=18, help="PyTorch CNN training epochs")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed")

    p_pred = sub.add_parser("predict-image", help="Detect & classify acne lesions in a single image")
    p_pred.add_argument("image", help="Path to input skin/face image")
    p_pred.add_argument("--artifacts-dir", default="artifacts", help="Trained artifacts directory")
    p_pred.add_argument("--out-image", default=None, help="Optional output path for annotated image")
    p_pred.add_argument("--threshold", type=float, default=0.28, help="Detector confidence threshold")

    p_serve = sub.add_parser("serve", help="Launch the interactive Flask web dashboard")
    p_serve.add_argument("--artifacts-dir", default="artifacts", help="Trained artifacts directory")
    p_serve.add_argument("--data-dir", default="data/synthetic", help="Dataset directory for sample browsing")
    p_serve.add_argument("--host", default="127.0.0.1", help="Host interface")
    p_serve.add_argument("--port", type=int, default=5050, help="Port number")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-data":
        meta_df, ann_df = generate_synthetic_dataset(
            out_dir=args.out,
            n_images=args.n_images,
            image_size=args.image_size,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "out_dir": str(Path(args.out).resolve()),
                    "n_images": int(len(meta_df)),
                    "n_lesions": int(len(ann_df)),
                    "severity_counts": meta_df["severity_grade"].value_counts().to_dict(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        data_path = Path(args.data_dir)
        if not (data_path / "annotations.csv").exists():
            generate_synthetic_dataset(
                out_dir=data_path,
                n_images=args.n_images,
                seed=args.seed,
            )
        report = train_and_evaluate(
            data_dir=data_path,
            out_dir=args.out_dir,
            test_size=args.test_size,
            cnn_epochs=args.cnn_epochs,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "predict-image":
        analyzer = AcneAnalyzer.from_artifacts(args.artifacts_dir)
        res = analyzer.analyze_file(
            image_path=args.image,
            out_annotated_path=args.out_image,
            score_threshold=args.threshold,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "serve":
        app = create_app(artifacts_dir=args.artifacts_dir, data_dir=args.data_dir)
        app.run(host=args.host, port=args.port, debug=False)
        return 0

    return 1
