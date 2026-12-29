# Automated Acne Detection & Classification System (DermVision DS)

An end-to-end **Data Science & Computer Vision** project for **automated acne lesion detection, multi-class lesion classification, clinical severity grading, and Fitzpatrick skin-tone fairness auditing**.

## Key Data Science Capabilities

1. **Skin-Tone-Adaptive Candidate Lesion Detection (`features.py`)**
   - Uses local background illumination normalization in **CIELAB** (`L*`, `a*` erythema, `b*` yellowness) combined with Median Absolute Deviation (MAD) robust z-scoring, morphological filtering, hair/freckle rejection, and Non-Maximum Suppression (NMS) so detection adapts across light, medium, and deep skin tones.
2. **Domain-Grounded Dermatological Feature Engineering (`features.py`)**
   - Extracts **28 interpretable features** per candidate lesion: CIELAB & HSV statistics, perilesional healthy-skin contrast (`delta_a`, `delta_l`, `erythema_index`), radial core-vs-rim ratios (`center_to_rim_l_ratio`, `core_peak_l_diff` to separate pus-centered *pustules* from uniform *papules* and *comedones*), morphology (`equiv_diameter`, `circularity`, `solidity_proxy`), edge sharpness, and **Individual Typology Angle (ITA)** skin-tone context.
3. **Zero-Leakage Grouped Benchmarking + Hybrid PyTorch CNN (`pipeline.py`, `cnn_model.py`)**
   - Splits strictly by `image_id` (`GroupShuffleSplit` and `StratifiedGroupKFold`) so lesions from the same image never leak across train/validation/test folds.
   - Benchmarks **Logistic Regression**, **Random Forest**, and **HistGradientBoosting** against a **PyTorch `AcnePatchCNN`** (trained on 32x32 lesion crops), and combines the winning tabular model with the CNN via soft voting.
4. **Clinical Severity Grading & Fitzpatrick Skin-Tone Fairness Audit (`schema.py`, `pipeline.py`)**
   - Computes an IGA/GAGS-inspired clinical severity grade (`Clear`, `Mild`, `Moderate`, `Severe`) from weighted lesion counts (`comedone`, `papule`, `pustule`, `nodule`).
   - Evaluates Detection Precision/Recall/F1 @ IoU >= 0.4, Mean IoU, Lesion Count MAE, Severity Accuracy, and stratified fairness metrics across **Fitzpatrick I–II, III–IV, and V–VI**.

## Project Structure

```text
acne-detection-ds/
├── app.py                              # Flask dashboard entry point
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   └── acne_detector/
│       ├── __init__.py
│       ├── __main__.py
│       ├── schema.py                   # Lesion taxonomy, 28-feature schema, clinical severity rules
│       ├── dataset.py                  # Multi-Fitzpatrick synthetic skin generator & CSV loader
│       ├── features.py                 # CIELAB candidate detector, 28 features, cropper, IoU matcher
│       ├── cnn_model.py                # PyTorch 32x32 AcnePatchCNN + CPU trainer
│       ├── pipeline.py                 # Grouped CV, CNN training, detection eval, fairness audit, plots
│       ├── inference.py                # End-to-end AcneAnalyzer + bounding-box annotation renderer
│       ├── cli.py                      # CLI: generate-data, train, predict-image, serve
│       ├── web.py                      # Flask API + dashboard routes
│       ├── templates/index.html        # Interactive DermVision DS web dashboard
│       └── static/style.css
└── tests/
    └── test_acne_detector.py
```

## Quickstart

Run inside `acne-detection-ds` with `PYTHONPATH=src` (or after `pip install -e .`):

### 1. Generate synthetic dataset & train/benchmark models
```powershell
$env:PYTHONPATH="src"
python -m acne_detector train --n-images 180 --out-dir artifacts
```
Outputs:
- `data/synthetic/images/*.png`, `annotations.csv`, `images_metadata.csv`
- `artifacts/model_bundle.joblib` & `artifacts/cnn_weights.pt`
- `artifacts/metrics_report.json`
- `artifacts/evaluation_plots.png`
- `artifacts/test_predictions.csv`

### 2. Analyze a single image from the CLI
```powershell
python -m acne_detector predict-image data/synthetic/images/acne_0005.png --artifacts-dir artifacts --out-image artifacts/sample_annotated.png
```

### 3. Launch the Interactive Flask Dashboard
```powershell
python app.py
# Or: python -m acne_detector serve --artifacts-dir artifacts --data-dir data/synthetic --port 5050
```
Open `http://127.0.0.1:5050` to inspect model benchmarks, the Fitzpatrick skin-tone fairness audit, and upload or click test skin images for live bounding-box detection & lesion classification.

### 4. Run unit & integration tests
```powershell
python -m unittest discover -s tests -v
```

## Extending to Real Dermatological Datasets (e.g., ACNE04)

Point `--data-dir` at any directory containing an `images/` folder and `annotations.csv` with columns `image_id,image_path,lesion_class,x,y,w,h` (where `lesion_class` is in `comedone, papule, pustule, nodule`).
