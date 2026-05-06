import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns

    _HAS_SEABORN = True
except Exception:
    _HAS_SEABORN = False

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
import joblib


BASE = Path(__file__).resolve().parent
OUT = BASE / "research_outputs"

CLASS_ORDER: List[str] = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
CLASS_TO_INT: Dict[str, int] = {c: i for i, c in enumerate(CLASS_ORDER)}


def ensure_dirs() -> Dict[str, Path]:
    paths = {
        "confusion_matrix": OUT / "confusion_matrix",
        "roc_curves": OUT / "roc_curves",
        "precision_recall": OUT / "precision_recall",
        "feature_importance": OUT / "feature_importance",
        "model_performance": OUT / "model_performance",
        "cross_validation": OUT / "cross_validation",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def load_losocv_summary() -> Dict[str, Any]:
    p = BASE / "results" / "reports" / "metrics_summary_losocv.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_confusion_matrix(*, cm: np.ndarray, save_path: Path, title: str) -> None:
    plt.figure(figsize=(6.2, 5.2))
    if _HAS_SEABORN:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER,
        )
    else:
        plt.imshow(cm, cmap="Blues", interpolation="nearest")
        plt.colorbar()
        plt.xticks(range(len(CLASS_ORDER)), CLASS_ORDER)
        plt.yticks(range(len(CLASS_ORDER)), CLASS_ORDER)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_roc_ovr(
    *,
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_img: Path,
    save_json: Path,
) -> Dict[str, Any]:
    fpr: Dict[int, np.ndarray] = {}
    tpr: Dict[int, np.ndarray] = {}
    roc_auc: Dict[int, float] = {}

    for i in range(len(CLASS_ORDER)):
        y_true_bin = (y_true == i).astype(int)
        fpr[i], tpr[i], _ = roc_curve(y_true_bin, y_score[:, i])
        roc_auc[i] = float(auc(fpr[i], tpr[i]))

    auc_macro = float(np.mean([roc_auc[i] for i in range(len(CLASS_ORDER))]))

    plt.figure(figsize=(7.0, 5.8))
    colors = ["#2563EB", "#7C3AED", "#059669"]
    for i, cls in enumerate(CLASS_ORDER):
        plt.plot(
            fpr[i],
            tpr[i],
            color=colors[i],
            lw=2,
            label=f"{cls} (AUC={roc_auc[i]:.4f})",
        )
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (One-vs-Rest) — Random Forest")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(save_img, dpi=300, bbox_inches="tight")
    plt.close()

    def _sample(arr: np.ndarray, max_points: int = 250) -> List[float]:
        if arr.size <= max_points:
            return [float(x) for x in arr]
        step = max(1, arr.size // max_points)
        return [float(x) for x in arr[::step]]

    roc_values = {
        "class_order": CLASS_ORDER,
        "auc_per_class": {cls: float(roc_auc[i]) for i, cls in enumerate(CLASS_ORDER)},
        "auc_macro": auc_macro,
        "fpr_sample_points": {CLASS_ORDER[i]: _sample(fpr[i]) for i in range(len(CLASS_ORDER))},
        "tpr_sample_points": {CLASS_ORDER[i]: _sample(tpr[i]) for i in range(len(CLASS_ORDER))},
    }
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(roc_values, f, indent=2)

    return roc_values


def plot_pr_ovr(*, y_true: np.ndarray, y_score: np.ndarray, save_img: Path) -> Dict[str, float]:
    plt.figure(figsize=(7.0, 5.8))
    colors = ["#2563EB", "#7C3AED", "#059669"]
    pr_auc: Dict[str, float] = {}

    for i, cls in enumerate(CLASS_ORDER):
        y_true_bin = (y_true == i).astype(int)
        precision, recall, _ = precision_recall_curve(y_true_bin, y_score[:, i])
        ap = float(average_precision_score(y_true_bin, y_score[:, i]))
        pr_auc[cls] = ap
        plt.plot(recall, precision, lw=2, color=colors[i], label=f"{cls} (AP={ap:.4f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (One-vs-Rest) — Random Forest")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(save_img, dpi=300, bbox_inches="tight")
    plt.close()
    return pr_auc


def plot_feature_importance(
    *,
    importances: np.ndarray,
    save_img: Path,
    save_json: Path,
    top_k: int = 10,
) -> Dict[str, Any]:
    n = int(importances.shape[0])
    feature_names = [f"feature_{i}" for i in range(n)]
    idx = np.argsort(importances)[::-1][:top_k]
    top = [{"feature": feature_names[int(i)], "score": float(importances[int(i)])} for i in idx]

    with open(save_json, "w", encoding="utf-8") as f:
        json.dump({"top_features": top}, f, indent=2)

    plt.figure(figsize=(9.0, 5.8))
    labels = [t["feature"] for t in top][::-1]
    scores = [t["score"] for t in top][::-1]
    plt.barh(labels, scores, color="#2563EB")
    plt.xlabel("Feature importance (Gini)")
    plt.ylabel("Feature")
    plt.title("Random Forest — Top 10 Feature Importances")
    plt.tight_layout()
    plt.savefig(save_img, dpi=300, bbox_inches="tight")
    plt.close()
    return {"top_features": top}


def plot_model_performance_bar(*, metrics: Dict[str, float], save_img: Path) -> None:
    plt.figure(figsize=(8.2, 5.0))
    keys = list(metrics.keys())
    values = [metrics[k] for k in keys]
    xs = np.arange(len(values))
    palette = ["#2563EB", "#7C3AED", "#059669", "#F59E0B"]
    plt.bar(xs, values, color=palette[: len(values)])
    plt.xticks(xs, keys, rotation=25, ha="right")
    plt.ylabel("Score")
    plt.title("Random Forest — LOSOCV Mean Performance")
    for i, v in enumerate(values):
        plt.text(i, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(save_img, dpi=300, bbox_inches="tight")
    plt.close()


def plot_cv_fold_accuracy(*, folds: List[Dict[str, Any]], save_img: Path, save_json: Path) -> Dict[str, Any]:
    subject_ids = [int(f["fold_subject_id"]) for f in folds]
    accs = [float(f["accuracy"]) for f in folds]
    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs, ddof=0))

    plt.figure(figsize=(7.5, 5.2))
    plt.plot(subject_ids, accs, marker="o", lw=2, color="#2563EB")
    plt.axhline(mean_acc, color="#059669", ls="--", lw=1.5, label=f"Mean={mean_acc:.4f}")
    plt.fill_between(
        subject_ids,
        np.array(accs) - std_acc,
        np.array(accs) + std_acc,
        color="#059669",
        alpha=0.15,
        label=f"+/- 1 std={std_acc:.4f}",
    )
    plt.xticks(subject_ids, [str(x) for x in subject_ids])
    plt.xlabel("Held-out subject (fold)")
    plt.ylabel("Fold accuracy")
    plt.title("Random Forest — LOSOCV Fold-wise Accuracy")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(save_img, dpi=300, bbox_inches="tight")
    plt.close()

    payload = {
        "class_order": CLASS_ORDER,
        "model_key": "random_forest_losocv",
        "folds": folds,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
    }
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    paths = ensure_dirs()

    ms = load_losocv_summary()
    rf_key = "random_forest_losocv"
    rf_summary = ms["results"][rf_key]

    y_true_losocv = [int(x) for x in rf_summary["y_true"]]
    y_pred_losocv = [int(x) for x in rf_summary["y_pred"]]
    labels_int = [CLASS_TO_INT[c] for c in CLASS_ORDER]
    cm = confusion_matrix(y_true_losocv, y_pred_losocv, labels=labels_int)

    plot_confusion_matrix(
        cm=cm,
        save_path=paths["confusion_matrix"] / "confusion_matrix.png",
        title="Random Forest — LOSOCV Confusion Matrix",
    )

    X_test_path = BASE / "results" / "X_test_processed.csv"
    y_test_path = BASE / "results" / "y_test.csv"
    if not X_test_path.exists():
        raise FileNotFoundError(f"Missing {X_test_path}")
    if not y_test_path.exists():
        raise FileNotFoundError(f"Missing {y_test_path}")

    X_test = pd.read_csv(X_test_path).values
    y_test_df = pd.read_csv(y_test_path)
    if y_test_df.shape[1] == 1:
        y_test = y_test_df.iloc[:, 0].values
    else:
        y_test = y_test_df.values.ravel()
    y_test = np.array([int(x) for x in y_test])

    rf_model_path = BASE / "results" / "models" / "random_forest_model.joblib"
    if not rf_model_path.exists():
        raise FileNotFoundError(f"Missing {rf_model_path}")
    rf_model = joblib.load(rf_model_path)

    if not hasattr(rf_model, "predict_proba"):
        raise RuntimeError("RandomForest model does not expose predict_proba for ROC/PR curves")

    # X_test_processed.csv is already standardized from the training scaler.
    y_score = rf_model.predict_proba(X_test)

    roc_values = plot_roc_ovr(
        y_true=y_test,
        y_score=y_score,
        save_img=paths["roc_curves"] / "roc_curve.png",
        save_json=paths["roc_curves"] / "roc_values.json",
    )
    plot_pr_ovr(
        y_true=y_test,
        y_score=y_score,
        save_img=paths["precision_recall"] / "pr_curve.png",
    )

    if not hasattr(rf_model, "feature_importances_"):
        raise RuntimeError("RandomForest model does not expose feature_importances_")
    plot_feature_importance(
        importances=rf_model.feature_importances_,
        save_img=paths["feature_importance"] / "feature_importance.png",
        save_json=paths["feature_importance"] / "feature_importance.json",
        top_k=10,
    )

    perf_metrics = {
        "Accuracy": float(rf_summary["mean_accuracy"]),
        "Precision (weighted)": float(rf_summary["mean_precision"]),
        "Recall (weighted)": float(rf_summary["mean_recall"]),
        "F1-score (weighted)": float(rf_summary["mean_f1"]),
    }
    plot_model_performance_bar(
        metrics=perf_metrics,
        save_img=paths["model_performance"] / "performance.png",
    )

    folds = [
        {"fold_subject_id": int(r["subject_id"]), "accuracy": float(r["accuracy"])}
        for r in rf_summary["per_subject_results"]
    ]
    folds = sorted(folds, key=lambda x: x["fold_subject_id"])
    cv_payload = plot_cv_fold_accuracy(
        folds=folds,
        save_img=paths["cross_validation"] / "cv_results.png",
        save_json=paths["cross_validation"] / "cv_results.json",
    )

    print("research_outputs generated successfully.")
    print("OUT:", OUT)
    print("ROC AUC per class:", roc_values["auc_per_class"])
    print("ROC AUC macro:", roc_values["auc_macro"])
    print("CV mean/std accuracy:", cv_payload["mean_accuracy"], cv_payload["std_accuracy"])


if __name__ == "__main__":
    main()

