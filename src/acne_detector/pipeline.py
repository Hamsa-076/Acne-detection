"""End-to-end training, cross-validation, detection evaluation, and fairness auditing pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .cnn_model import TorchPatchClassifier  # noqa: E402
from .dataset import estimate_background_ita, load_dataset_tables  # noqa: E402
from .features import (  # noqa: E402
    compute_iou,
    detect_lesion_candidates,
    extract_lesion_features,
    extract_lesion_patch,
    match_detections_to_ground_truth,
)
from .schema import (  # noqa: E402
    FEATURE_COLUMNS,
    FITZPATRICK_GROUPS,
    LESION_CLASSES,
    SEVERITY_GRADES,
    compute_clinical_severity,
)


def build_tabular_candidates(seed: int = 42) -> Dict[str, Pipeline]:
    """Construct tabular ML pipelines for lesion classification."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1500,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=220,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.06,
                        max_depth=6,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def extract_ground_truth_table(
    data_dir: Path,
    ann_df: pd.DataFrame,
    patch_size: int = 32,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Extract 28 dermatological features and 32x32 crops for every ground-truth lesion."""
    feature_rows: List[Dict[str, Any]] = []
    patches: List[np.ndarray] = []

    for image_path_rel, grp in ann_df.groupby("image_path"):
        img_full = data_dir / str(image_path_rel)
        bgr = cv2.imread(str(img_full))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {img_full}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bg_cache = estimate_background_ita(rgb)

        for _, row in grp.iterrows():
            bbox = (int(row["x"]), int(row["y"]), int(row["w"]), int(row["h"]))
            feats = extract_lesion_features(rgb, bbox, bg_ita_cache=bg_cache)
            patch = extract_lesion_patch(rgb, bbox, patch_size=patch_size)
            patches.append(patch)

            record: Dict[str, Any] = {
                "image_id": row["image_id"],
                "image_path": row["image_path"],
                "lesion_class": row["lesion_class"],
                "fitzpatrick_group": row.get("fitzpatrick_group", "Medium (III-IV)"),
            }
            record.update(feats)
            feature_rows.append(record)

    feat_df = pd.DataFrame(feature_rows)
    patch_arr = np.stack(patches, axis=0) if patches else np.empty((0, patch_size, patch_size, 3), dtype=np.uint8)
    return feat_df, patch_arr


def _train_proposal_verifier(
    data_dir: Path,
    train_meta: pd.DataFrame,
    train_ann: pd.DataFrame,
    x_gt_train: pd.DataFrame,
    seed: int = 42,
) -> Optional[Pipeline]:
    """Train a binary Lesion vs. Background Skin verifier via hard-negative mining on train images."""
    pos_rows: List[Dict[str, float]] = x_gt_train.to_dict(orient="records")
    neg_rows: List[Dict[str, float]] = []

    for _, meta_row in train_meta.iterrows():
        image_id = str(meta_row["image_id"])
        img_full = data_dir / str(meta_row["image_path"])
        bgr = cv2.imread(str(img_full))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bg_cache = estimate_background_ita(rgb)

        gt_sub = train_ann[train_ann["image_id"] == image_id] if len(train_ann) else pd.DataFrame()
        gt_boxes = [
            (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))
            for _, r in gt_sub.iterrows()
        ]
        candidates = detect_lesion_candidates(rgb)
        if not candidates:
            continue

        pred_boxes = [tuple(c["bbox"]) for c in candidates]
        matches, un_pred, _ = match_detections_to_ground_truth(
            pred_boxes, gt_boxes, iou_threshold=0.35
        )
        for pi, _, _ in matches:
            pos_rows.append(extract_lesion_features(rgb, pred_boxes[pi], bg_ita_cache=bg_cache))
        for pi in un_pred:
            # Keep clean hard negatives that don't overlap any ground-truth lesion
            pb = pred_boxes[pi]
            max_iou = max((compute_iou(pb, gb) for gb in gt_boxes), default=0.0)
            if max_iou < 0.12:
                neg_rows.append(extract_lesion_features(rgb, pb, bg_ita_cache=bg_cache))

    if not neg_rows or not pos_rows:
        return None

    x_ver = pd.DataFrame(pos_rows + neg_rows, columns=list(FEATURE_COLUMNS))
    y_ver = np.array([1] * len(pos_rows) + [0] * len(neg_rows), dtype=np.int64)

    verifier = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.07,
                    max_depth=5,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    verifier.fit(x_ver, y_ver)
    return verifier


def _evaluate_end_to_end_images(
    data_dir: Path,
    test_meta: pd.DataFrame,
    test_ann: pd.DataFrame,
    classifier_model: Any,
    cnn_model: Optional[TorchPatchClassifier],
    proposal_verifier: Optional[Any] = None,
    blend_cnn_weight: float = 0.25,
    iou_threshold: float = 0.4,
    verifier_threshold: float = 0.50,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Run candidate detection + proposal verification + lesion classification + severity grading."""
    idx_to_class = {i: c for i, c in enumerate(LESION_CLASSES)}

    total_tp = 0
    total_fp = 0
    total_fn = 0
    matched_ious: List[float] = []
    matched_gt_labels: List[str] = []
    matched_pred_labels: List[str] = []

    gt_counts_list: List[int] = []
    pred_counts_list: List[int] = []
    gt_severities: List[str] = []
    pred_severities: List[str] = []
    per_image_rows: List[Dict[str, Any]] = []

    for _, meta_row in test_meta.iterrows():
        image_id = str(meta_row["image_id"])
        img_full = data_dir / str(meta_row["image_path"])
        bgr = cv2.imread(str(img_full))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bg_cache = estimate_background_ita(rgb)

        gt_sub = test_ann[test_ann["image_id"] == image_id] if len(test_ann) else pd.DataFrame()
        gt_boxes = [
            (int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"]))
            for _, r in gt_sub.iterrows()
        ]
        gt_labels = [str(r["lesion_class"]) for _, r in gt_sub.iterrows()]

        candidates = detect_lesion_candidates(rgb)
        pred_boxes = [tuple(c["bbox"]) for c in candidates]

        if pred_boxes:
            feat_df = pd.DataFrame(
                [extract_lesion_features(rgb, b, bg_ita_cache=bg_cache) for b in pred_boxes],
                columns=list(FEATURE_COLUMNS),
            )
            if proposal_verifier is not None:
                is_lesion_prob = proposal_verifier.predict_proba(feat_df)[:, 1]
                keep_mask = is_lesion_prob >= verifier_threshold
                pred_boxes = [b for b, k in zip(pred_boxes, keep_mask) if k]
                feat_df = feat_df.loc[keep_mask].reset_index(drop=True)

        if pred_boxes:
            tab_probs = classifier_model.predict_proba(feat_df)
            if cnn_model is not None and blend_cnn_weight > 0.0:
                patches = np.stack([extract_lesion_patch(rgb, b, 32) for b in pred_boxes], axis=0)
                cnn_probs = cnn_model.predict_proba(patches)
                probs = (1.0 - blend_cnn_weight) * tab_probs + blend_cnn_weight * cnn_probs
            else:
                probs = tab_probs
            pred_indices = np.argmax(probs, axis=1)
            pred_labels = [idx_to_class[int(i)] for i in pred_indices]
        else:
            pred_labels = []

        matches, un_pred, un_gt = match_detections_to_ground_truth(
            pred_boxes, gt_boxes, iou_threshold=iou_threshold
        )
        tp = len(matches)
        fp = len(un_pred)
        fn = len(un_gt)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        for pi, gi, iou in matches:
            matched_ious.append(iou)
            matched_pred_labels.append(pred_labels[pi])
            matched_gt_labels.append(gt_labels[gi])

        pred_counts = {c: pred_labels.count(c) for c in LESION_CLASSES}
        pred_sev, pred_score = compute_clinical_severity(pred_counts)
        gt_sev = str(meta_row["severity_grade"])

        gt_counts_list.append(len(gt_boxes))
        pred_counts_list.append(len(pred_boxes))
        gt_severities.append(gt_sev)
        pred_severities.append(pred_sev)

        per_image_rows.append(
            {
                "image_id": image_id,
                "fitzpatrick_group": str(meta_row["fitzpatrick_group"]),
                "gt_total": len(gt_boxes),
                "pred_total": len(pred_boxes),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "gt_severity": gt_sev,
                "pred_severity": pred_sev,
                "pred_weighted_score": pred_score,
                "severity_correct": int(gt_sev == pred_sev),
            }
        )

    det_precision = total_tp / max(1, total_tp + total_fp)
    det_recall = total_tp / max(1, total_tp + total_fn)
    det_f1 = (
        2.0 * det_precision * det_recall / (det_precision + det_recall)
        if (det_precision + det_recall) > 0
        else 0.0
    )

    e2e_cls_macro_f1 = (
        float(f1_score(matched_gt_labels, matched_pred_labels, labels=list(LESION_CLASSES), average="macro", zero_division=0))
        if matched_gt_labels
        else 0.0
    )
    e2e_cls_acc = (
        float(accuracy_score(matched_gt_labels, matched_pred_labels))
        if matched_gt_labels
        else 0.0
    )

    sev_acc = float(accuracy_score(gt_severities, pred_severities)) if gt_severities else 0.0
    sev_macro_f1 = (
        float(f1_score(gt_severities, pred_severities, labels=list(SEVERITY_GRADES), average="macro", zero_division=0))
        if gt_severities
        else 0.0
    )
    count_mae = float(mean_absolute_error(gt_counts_list, pred_counts_list)) if gt_counts_list else 0.0

    pred_df = pd.DataFrame(per_image_rows)

    # Skin-tone fairness audit across Fitzpatrick groups
    fairness_audit: Dict[str, Dict[str, Any]] = {}
    for tone in FITZPATRICK_GROUPS:
        sub = pred_df[pred_df["fitzpatrick_group"] == tone]
        if len(sub) == 0:
            continue
        t_tp = int(sub["tp"].sum())
        t_fp = int(sub["fp"].sum())
        t_fn = int(sub["fn"].sum())
        t_prec = t_tp / max(1, t_tp + t_fp)
        t_rec = t_tp / max(1, t_tp + t_fn)
        t_f1 = 2.0 * t_prec * t_rec / (t_prec + t_rec) if (t_prec + t_rec) > 0 else 0.0
        fairness_audit[tone] = {
            "n_images": int(len(sub)),
            "detection_precision": round(t_prec, 4),
            "detection_recall": round(t_rec, 4),
            "detection_f1": round(t_f1, 4),
            "severity_accuracy": round(float(sub["severity_correct"].mean()), 4),
            "count_mae": round(float(mean_absolute_error(sub["gt_total"], sub["pred_total"])), 3),
        }

    summary = {
        "iou_threshold": iou_threshold,
        "n_test_images": int(len(test_meta)),
        "total_gt_lesions": int(total_tp + total_fn),
        "total_pred_lesions": int(total_tp + total_fp),
        "true_positives": int(total_tp),
        "false_positives": int(total_fp),
        "false_negatives": int(total_fn),
        "detection_precision": round(det_precision, 4),
        "detection_recall": round(det_recall, 4),
        "detection_f1": round(det_f1, 4),
        "mean_matched_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "matched_lesion_accuracy": round(e2e_cls_acc, 4),
        "matched_lesion_macro_f1": round(e2e_cls_macro_f1, 4),
        "lesion_count_mae": round(count_mae, 3),
        "severity_accuracy": round(sev_acc, 4),
        "severity_macro_f1": round(sev_macro_f1, 4),
        "fairness_by_fitzpatrick": fairness_audit,
    }
    return summary, pred_df


def _generate_evaluation_plots(
    out_path: Path,
    cv_summary: Dict[str, Dict[str, float]],
    cnn_test_metrics: Dict[str, float],
    cm: np.ndarray,
    top_features: List[Tuple[str, float]],
    fairness_by_tone: Dict[str, Dict[str, Any]],
) -> None:
    """Create a 4-panel publication-grade diagnostic plot saved to `out_path`."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    # 1. Model Comparison (CV Macro-F1 & Test Macro-F1)
    ax = axes[0, 0]
    model_names = list(cv_summary.keys()) + ["PyTorch AcnePatchCNN"]
    macro_f1s = [cv_summary[m]["cv_macro_f1_mean"] for m in cv_summary] + [cnn_test_metrics["test_macro_f1"]]
    bal_accs = [cv_summary[m]["cv_balanced_acc_mean"] for m in cv_summary] + [cnn_test_metrics["test_balanced_acc"]]

    x_pos = np.arange(len(model_names))
    width = 0.35
    b1 = ax.bar(x_pos - width / 2, macro_f1s, width, label="Macro F1", color="#0ea5e9")
    b2 = ax.bar(x_pos + width / 2, bal_accs, width, label="Balanced Acc", color="#6366f1")
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_names, rotation=14, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Model Benchmark (5-Fold Group CV & CNN Test)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    # 2. Lesion Confusion Matrix
    ax = axes[0, 1]
    cm_norm = cm.astype(float) / np.maximum(1, cm.sum(axis=1, keepdims=True))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(LESION_CLASSES)))
    ax.set_yticks(range(len(LESION_CLASSES)))
    ax.set_xticklabels(LESION_CLASSES, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(LESION_CLASSES, fontsize=9)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Held-Out Lesion Classification Confusion Matrix", fontweight="bold")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.55 else "#0f172a"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 3. Top-10 Permutation Feature Importances
    ax = axes[1, 0]
    top_rev = list(reversed(top_features[:10]))
    names = [n for n, _ in top_rev]
    vals = [v for _, v in top_rev]
    ax.barh(names, vals, color="#14b8a6")
    ax.set_xlabel("Permutation Importance (Macro F1 Drop)")
    ax.set_title("Top-10 Dermatological Biomarker Features", fontweight="bold")
    ax.tick_params(axis="y", labelsize=8.5)

    # 4. Skin-Tone Fairness Audit
    ax = axes[1, 1]
    tones = [t for t in FITZPATRICK_GROUPS if t in fairness_by_tone]
    if tones:
        det_f1s = [fairness_by_tone[t]["detection_f1"] for t in tones]
        det_recs = [fairness_by_tone[t]["detection_recall"] for t in tones]
        sev_accs = [fairness_by_tone[t]["severity_accuracy"] for t in tones]
        tx = np.arange(len(tones))
        w = 0.25
        ax.bar(tx - w, det_recs, w, label="Detection Recall", color="#f59e0b")
        ax.bar(tx, det_f1s, w, label="Detection F1", color="#0ea5e9")
        ax.bar(tx + w, sev_accs, w, label="Severity Acc", color="#10b981")
        ax.set_ylim(0.0, 1.08)
        ax.set_xticks(tx)
        ax.set_xticklabels(tones, fontsize=9)
        ax.set_ylabel("Score")
        ax.legend(loc="lower right", frameon=True)
    ax.set_title("Fairness Audit Across Fitzpatrick Skin Tones", fontweight="bold")

    fig.suptitle(
        "Automated Acne Detection & Classification — Evaluation Report",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def train_and_evaluate(
    data_dir: str | Path,
    out_dir: str | Path,
    test_size: float = 0.22,
    n_splits: int = 5,
    cnn_epochs: int = 18,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run grouped CV benchmarking, PyTorch CNN training, detection eval, and fairness audit."""
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta_df, ann_df = load_dataset_tables(data_path)
    feat_df, patches = extract_ground_truth_table(data_path, ann_df, patch_size=32)

    class_to_idx = {c: i for i, c in enumerate(LESION_CLASSES)}
    y_all = feat_df["lesion_class"].map(class_to_idx).to_numpy(dtype=np.int64)
    x_all = feat_df[list(FEATURE_COLUMNS)]
    groups_all = feat_df["image_id"].to_numpy()

    # Split strictly by image_id (stratified by severity_grade) so Clear images
    # and lesion-bearing images are both cleanly represented without leakage
    strat_col = meta_df["severity_grade"].astype(str)
    if strat_col.value_counts().min() >= 2:
        img_splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr_img_idx, te_img_idx = next(img_splitter.split(meta_df, strat_col))
    else:
        n_te = max(1, int(round(len(meta_df) * test_size)))
        tr_img_idx = np.arange(0, len(meta_df) - n_te)
        te_img_idx = np.arange(len(meta_df) - n_te, len(meta_df))

    train_image_ids = set(meta_df.iloc[tr_img_idx]["image_id"].astype(str))
    test_image_ids = set(meta_df.iloc[te_img_idx]["image_id"].astype(str))

    train_mask = feat_df["image_id"].astype(str).isin(train_image_ids).to_numpy()
    test_mask = feat_df["image_id"].astype(str).isin(test_image_ids).to_numpy()
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    x_train, y_train, g_train = x_all.iloc[train_idx], y_all[train_idx], groups_all[train_idx]
    x_test, y_test = x_all.iloc[test_idx], y_all[test_idx]
    patches_train, patches_test = patches[train_idx], patches[test_idx]

    # 1. Stratified Group K-Fold CV across classical tabular ML models
    n_unique_train_imgs = len(np.unique(g_train))
    actual_splits = min(n_splits, max(2, n_unique_train_imgs))
    sgkf = StratifiedGroupKFold(n_splits=actual_splits)
    candidates = build_tabular_candidates(seed=seed)

    cv_summary: Dict[str, Dict[str, float]] = {}
    best_name = ""
    best_cv_f1 = -1.0

    for name, pipe in candidates.items():
        fold_f1s: List[float] = []
        fold_accs: List[float] = []
        for tr_i, val_i in sgkf.split(x_train, y_train, groups=g_train):
            pipe.fit(x_train.iloc[tr_i], y_train[tr_i])
            preds = pipe.predict(x_train.iloc[val_i])
            fold_f1s.append(float(f1_score(y_train[val_i], preds, average="macro", zero_division=0)))
            fold_accs.append(float(balanced_accuracy_score(y_train[val_i], preds)))

        mean_f1 = float(np.mean(fold_f1s))
        cv_summary[name] = {
            "cv_macro_f1_mean": round(mean_f1, 4),
            "cv_macro_f1_std": round(float(np.std(fold_f1s)), 4),
            "cv_balanced_acc_mean": round(float(np.mean(fold_accs)), 4),
        }
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_name = name

    # Fit winning tabular pipeline on all training lesions
    best_tabular = build_tabular_candidates(seed=seed)[best_name]
    best_tabular.fit(x_train, y_train)
    tab_test_probs = best_tabular.predict_proba(x_test)
    tab_test_preds = np.argmax(tab_test_probs, axis=1)

    # 2. Train PyTorch CNN on 32x32 lesion crops
    counts = np.bincount(y_train, minlength=len(LESION_CLASSES)).astype(np.float32)
    class_weights = np.where(counts > 0, len(y_train) / (len(LESION_CLASSES) * np.maximum(counts, 1.0)), 1.0)
    cnn_clf = TorchPatchClassifier(
        num_classes=len(LESION_CLASSES),
        epochs=cnn_epochs,
        seed=seed,
    )
    cnn_clf.fit(patches_train, y_train, class_weights=class_weights)
    cnn_test_probs = cnn_clf.predict_proba(patches_test)
    cnn_test_preds = np.argmax(cnn_test_probs, axis=1)

    cnn_test_metrics = {
        "test_macro_f1": round(float(f1_score(y_test, cnn_test_preds, average="macro", zero_division=0)), 4),
        "test_balanced_acc": round(float(balanced_accuracy_score(y_test, cnn_test_preds)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, cnn_test_preds)), 4),
    }

    # 3. Soft-voting Hybrid Ensemble (75% best tabular + 25% PyTorch CNN)
    blend_weight = 0.25
    ens_probs = (1.0 - blend_weight) * tab_test_probs + blend_weight * cnn_test_probs
    ens_preds = np.argmax(ens_probs, axis=1)

    cm = confusion_matrix(y_test, ens_preds, labels=list(range(len(LESION_CLASSES))))
    cls_rep = classification_report(
        y_test,
        ens_preds,
        labels=list(range(len(LESION_CLASSES))),
        target_names=list(LESION_CLASSES),
        output_dict=True,
        zero_division=0,
    )

    # Permutation feature importance on held-out test lesions
    perm = permutation_importance(
        best_tabular,
        x_test,
        y_test,
        scoring="f1_macro",
        n_repeats=8,
        random_state=seed,
        n_jobs=-1,
    )
    top_features = sorted(
        [(col, round(float(imp), 5)) for col, imp in zip(FEATURE_COLUMNS, perm.importances_mean)],
        key=lambda t: t[1],
        reverse=True,
    )

    # 4. Stage-1.5 Hard-Negative Mining Proposal Verifier + End-to-End Test Evaluation
    train_meta = meta_df[meta_df["image_id"].astype(str).isin(train_image_ids)].copy()
    train_ann = ann_df[ann_df["image_id"].astype(str).isin(train_image_ids)].copy()
    proposal_verifier = _train_proposal_verifier(
        data_dir=data_path,
        train_meta=train_meta,
        train_ann=train_ann,
        x_gt_train=x_train,
        seed=seed,
    )

    test_meta = meta_df[meta_df["image_id"].astype(str).isin(test_image_ids)].copy()
    test_ann = ann_df[ann_df["image_id"].astype(str).isin(test_image_ids)].copy()
    e2e_summary, test_pred_df = _evaluate_end_to_end_images(
        data_dir=data_path,
        test_meta=test_meta,
        test_ann=test_ann,
        classifier_model=best_tabular,
        cnn_model=cnn_clf,
        proposal_verifier=proposal_verifier,
        blend_cnn_weight=blend_weight,
        iou_threshold=0.4,
    )

    # Save artifacts
    cnn_weights_path = out_path / "cnn_weights.pt"
    cnn_clf.save_weights(str(cnn_weights_path))

    bundle = {
        "best_tabular_name": best_name,
        "tabular_pipeline": best_tabular,
        "proposal_verifier": proposal_verifier,
        "verifier_threshold": 0.50,
        "cnn_weights_filename": "cnn_weights.pt",
        "blend_cnn_weight": blend_weight,
        "lesion_classes": list(LESION_CLASSES),
        "feature_columns": list(FEATURE_COLUMNS),
        "class_to_idx": class_to_idx,
    }
    joblib.dump(bundle, out_path / "model_bundle.joblib")
    test_pred_df.to_csv(out_path / "test_predictions.csv", index=False)

    report: Dict[str, Any] = {
        "dataset": {
            "n_images": int(len(meta_df)),
            "n_train_images": int(len(train_image_ids)),
            "n_test_images": int(len(test_image_ids)),
            "n_lesions_total": int(len(feat_df)),
            "n_lesions_train": int(len(train_idx)),
            "n_lesions_test": int(len(test_idx)),
            "class_distribution": {
                c: int((feat_df["lesion_class"] == c).sum()) for c in LESION_CLASSES
            },
            "fitzpatrick_distribution": {
                g: int((meta_df["fitzpatrick_group"] == g).sum()) for g in FITZPATRICK_GROUPS
            },
        },
        "cv_benchmark": cv_summary,
        "selected_tabular_model": best_name,
        "cnn_metrics": cnn_test_metrics,
        "cnn_history": cnn_clf.history,
        "hybrid_lesion_test_metrics": {
            "tabular_only_macro_f1": round(float(f1_score(y_test, tab_test_preds, average="macro", zero_division=0)), 4),
            "hybrid_macro_f1": round(float(f1_score(y_test, ens_preds, average="macro", zero_division=0)), 4),
            "hybrid_balanced_accuracy": round(float(balanced_accuracy_score(y_test, ens_preds)), 4),
            "hybrid_accuracy": round(float(accuracy_score(y_test, ens_preds)), 4),
            "per_class_report": cls_rep,
            "confusion_matrix": cm.tolist(),
        },
        "top_features": [{"feature": f, "importance": v} for f, v in top_features[:15]],
        "end_to_end_detection_and_grading": e2e_summary,
    }

    with open(out_path / "metrics_report.json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    _generate_evaluation_plots(
        out_path=out_path / "evaluation_plots.png",
        cv_summary=cv_summary,
        cnn_test_metrics=cnn_test_metrics,
        cm=cm,
        top_features=top_features,
        fairness_by_tone=e2e_summary["fairness_by_fitzpatrick"],
    )

    return report
