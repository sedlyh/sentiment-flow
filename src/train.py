"""
train.py — train and evaluate classifiers on the labeled feature matrix.

Loads data/processed/features.csv, splits by time (no shuffling — financial
data must be split chronologically to avoid future data leaking into training),
trains Logistic Regression and Random Forest, prints evaluation metrics,
saves both models and a scaler to models/.

Usage:
    python src/train.py
    python src/train.py --test-size 0.2

Outputs:
    models/logistic_regression.joblib  — trained Logistic Regression
    models/random_forest.joblib        — trained Random Forest
    models/scaler.joblib               — fitted StandardScaler (for predict.py)
    models/feature_columns.json        — ordered feature list (for predict.py)
    data/processed/confusion_matrix.png
    data/processed/feature_importance.png
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("data/processed")
MODELS_DIR    = Path("models")

# Columns the model trains on. 'close' is excluded — it would leak the raw
# price level into the model, making it memorise price ranges rather than
# learning directional signals. 'date' and 'ticker' are identifiers, not features.
FEATURE_COLS = [
    "price_change",
    "price_to_ma5", "price_to_ma10", "price_to_ma20",
    "price_above_ma5",
    "rsi14",
    "volume_change",
    "sentiment_mean",
    "sentiment_pos_ratio",
    "sentiment_neg_ratio",
    "headline_count",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _time_split(df: pd.DataFrame, test_size: float):
    """
    Split by time — oldest rows go to train, newest to test.

    Never use random shuffling on financial time series: if a future row
    ends up in the training set, the model 'sees the future' and will
    produce falsely optimistic evaluation results.
    """
    n = len(df)
    split = int(n * (1 - test_size))
    return df.iloc[:split].copy(), df.iloc[split:].copy()


def _print_metrics(name: str, y_test, y_pred) -> None:
    print(f"\n{'─' * 40}")
    print(f"  {name}")
    print(f"{'─' * 40}")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  F1       : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=["DOWN", "UP"], zero_division=0))


def _plot_confusion_matrices(y_test, predictions: dict, out_path: Path) -> None:
    """Save a side-by-side confusion matrix for all models."""
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_test, y_pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["DOWN", "UP"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["DOWN", "UP"])
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        fontsize=14, color=color)

    plt.suptitle("Confusion Matrices — SentimentFlow v1", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[train] Confusion matrix saved to {out_path}")


def _plot_feature_importance(rf: RandomForestClassifier, out_path: Path) -> None:
    """Save a horizontal bar chart of Random Forest feature importances."""
    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", ax=ax, color="steelblue", edgecolor="white")
    ax.set_title("Random Forest — Feature Importance", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.axvline(1 / len(FEATURE_COLS), color="red", linestyle="--",
               linewidth=0.8, label="Uniform baseline")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[train] Feature importance saved to {out_path}")


# ---------------------------------------------------------------------------
# Main training function (importable by evaluate.py and predict.py)
# ---------------------------------------------------------------------------

def train(test_size: float = 0.2) -> dict:
    """
    Full training run: load → split → scale → fit → evaluate → save.

    Args:
        test_size: Fraction of rows (newest) held out for evaluation.

    Returns:
        Dict with trained models, scaler, and test-set predictions.
    """
    # ── Load ──────────────────────────────────────────────────────────────
    path = PROCESSED_DIR / "features.csv"
    if not path.exists():
        print("[train] Error: data/processed/features.csv not found. Run features.py first.",
              file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"[train] Error: feature matrix is missing columns: {missing}", file=sys.stderr)
        sys.exit(1)

    print(f"[train] Loaded {len(df)} rows across {df['ticker'].nunique()} ticker(s).")

    # ── Time-based split ──────────────────────────────────────────────────
    train_df, test_df = _time_split(df, test_size)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["label"]
    X_test  = test_df[FEATURE_COLS]
    y_test  = test_df["label"]

    print(f"[train] Train: {len(X_train)} rows  "
          f"({train_df['date'].min().date()} → {train_df['date'].max().date()})")
    print(f"[train] Test:  {len(X_test)} rows  "
          f"({test_df['date'].min().date()} → {test_df['date'].max().date()})")

    # ── Scale ─────────────────────────────────────────────────────────────
    # Logistic Regression needs features on the same scale.
    # We fit the scaler on train only — never on test (that would leak test stats).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── Baseline ──────────────────────────────────────────────────────────
    majority_class = int(y_train.mode()[0])
    baseline_acc   = (y_test == majority_class).mean()
    label_name     = "UP" if majority_class == 1 else "DOWN"
    print(f"\n[train] Baseline (always predict {label_name}): {baseline_acc:.4f}")

    # ── Logistic Regression ───────────────────────────────────────────────
    print("\n[train] Fitting Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    _print_metrics("Logistic Regression", y_test, lr_pred)

    # ── Random Forest ─────────────────────────────────────────────────────
    print("[train] Fitting Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    _print_metrics("Random Forest", y_test, rf_pred)

    # ── Plots ─────────────────────────────────────────────────────────────
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    _plot_confusion_matrices(
        y_test,
        {"Logistic Regression": lr_pred, "Random Forest": rf_pred},
        PROCESSED_DIR / "confusion_matrix.png",
    )
    _plot_feature_importance(rf, PROCESSED_DIR / "feature_importance.png")

    # ── Save models ───────────────────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr,     MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(rf,     MODELS_DIR / "random_forest.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    with open(MODELS_DIR / "feature_columns.json", "w") as f:
        json.dump(FEATURE_COLS, f, indent=2)

    print(f"\n[train] Models saved to {MODELS_DIR}/")

    return {
        "lr": lr, "rf": rf, "scaler": scaler,
        "X_test": X_test_scaled, "y_test": y_test,
        "lr_pred": lr_pred, "rf_pred": rf_pred,
        "baseline_accuracy": baseline_acc,
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train classifiers on the SentimentFlow feature matrix."
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data (newest rows) held out for evaluation (default: 0.2)",
    )
    args = parser.parse_args()

    if not (0.05 <= args.test_size <= 0.5):
        print("[train] Error: --test-size must be between 0.05 and 0.5.", file=sys.stderr)
        sys.exit(1)

    train(test_size=args.test_size)
    print("\n[train] Done.")


if __name__ == "__main__":
    main()
