import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from preprocessing import CLASS_NAMES, get_group_kfold_splits, load_dataset
from feature_extraction import (
    combine_features,
    extract_bandpower,
    fit_csp,
    transform_csp,
)
from models import train_random_forest, train_svm


def compute_metrics(y_true, y_pred, is_imagined):
    """Computes overall, macro-F1, physical, and imagined classification metrics."""
    phys_mask = ~is_imagined
    imag_mask = is_imagined

    return {
        "overall_acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "physical_acc": accuracy_score(y_true[phys_mask], y_pred[phys_mask]),
        "imagined_acc": accuracy_score(y_true[imag_mask], y_pred[imag_mask]),
    }


def evaluate_baseline_cv(X, y, groups, is_imagined, n_splits=5):
    """Runs subject-grouped cross-validation for SVM and Random Forest without data leakage."""
    splits = get_group_kfold_splits(X, y, groups, n_splits=n_splits)
    bandpower = extract_bandpower(X)

    oof_preds = {
        "CSP + SVM": np.zeros_like(y),
        "CSP + Random Forest": np.zeros_like(y),
    }

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        # Fit CSP strictly on training subjects in this fold
        csp = fit_csp(X[train_idx], y[train_idx])
        csp_train = transform_csp(csp, X[train_idx])
        csp_test = transform_csp(csp, X[test_idx])

        X_train = combine_features(bandpower[train_idx], csp_train)
        X_test = combine_features(bandpower[test_idx], csp_test)
        y_train = y[train_idx]

        svm_model = train_svm(X_train, y_train)
        oof_preds["CSP + SVM"][test_idx] = svm_model.predict(X_test)

        rf_model = train_random_forest(X_train, y_train)
        oof_preds["CSP + Random Forest"][test_idx] = rf_model.predict(X_test)

    results = {}
    for model_name, preds in oof_preds.items():
        results[model_name] = compute_metrics(y, preds, is_imagined)
        results[model_name]["predictions"] = preds

    return results


def plot_confusion_matrix(y_true, y_pred, model_name="1D-CNN (EEGNet)", out_path="results/confusion_matrix.png"):
    """Saves a normalized confusion matrix heatmap across the 5 movement classes."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100

    labels = ["Rest", "Left Fist", "Right Fist", "Both Fists", "Both Feet"]
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Row Percentage (%)"},
    )
    plt.title(f"{model_name} Normalized Confusion Matrix (%)")
    plt.xlabel("Predicted Movement")
    plt.ylabel("True Movement")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_task_type_accuracy(results_dict, out_path="results/task_type_accuracy.png"):
    """Saves a grouped bar chart comparing Physical vs. Imagined accuracy across models."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    models = list(results_dict.keys())
    phys_scores = [results_dict[m]["physical_acc"] * 100 for m in models]
    imag_scores = [results_dict[m]["imagined_acc"] * 100 for m in models]

    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(7.5, 4.5))
    plt.bar(x - width / 2, phys_scores, width, label="Physical Movement", color="#2B6CB0")
    plt.bar(x + width / 2, imag_scores, width, label="Imagined Movement", color="#68D391")
    plt.axhline(20.0, color="gray", linestyle="--", linewidth=1, label="Random Guess (20%)")

    plt.xticks(x, models)
    plt.ylabel("Accuracy (%)")
    plt.title("Physical vs. Imagined Movement Accuracy Across Models")
    plt.ylim(0, 60)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


if __name__ == "__main__":
    # Quick smoke test on 3 subjects (matches preprocessing.py & models.py)
    X, y, groups, is_imagined = load_dataset(subjects=[1, 2, 3])
    results = evaluate_baseline_cv(X, y, groups, is_imagined, n_splits=3)

    for name, metrics in results.items():
        print(f"\n=== {name} ===")
        print(
            f"Overall Acc: {metrics['overall_acc']:.3f} | "
            f"Macro F1: {metrics['macro_f1']:.3f} | "
            f"Physical: {metrics['physical_acc']:.3f} | "
            f"Imagined: {metrics['imagined_acc']:.3f}"
        )
        print(classification_report(y, metrics["predictions"], target_names=CLASS_NAMES, zero_division=0))

    plot_confusion_matrix(y, results["CSP + SVM"]["predictions"], model_name="CSP + SVM")
    plot_task_type_accuracy(results)
    print("Saved evaluation plots to results/")
