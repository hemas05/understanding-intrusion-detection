"""
Re-implementation of Kaggle Notebook: "Understanding Intrusion Detection"
Original Author: Anirudh Thatipelli (copied from Nidhi Rastogi)
Source: https://www.kaggle.com/code/anirudh257/understanding-intrusion-detection
Dataset: https://www.kaggle.com/datasets/what0919/intrusion-detection

Re-implemented for modern scikit-learn (1.4+) with:
- Consistent LabelEncoder (fit_transform on train, transform on test)
- Updated ensemble hyperparameters (estimator, max_features, loss='log_loss')
- Reproducible random_state=42
- Additional diagnostic evaluation (classification report, confusion matrix)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, LabelEncoder]:
    """Load Train_data.csv and test_data.csv, drop Unnamed: 0, and encode categoricals."""
    df_train = pd.read_csv(DATA_DIR / "Train_data.csv")
    df_test = pd.read_csv(DATA_DIR / "test_data.csv")
    if "Unnamed: 0" in df_test.columns:
        df_test = df_test.drop("Unnamed: 0", axis=1)

    X_train = df_train.drop("xAttack", axis=1).copy()
    Y_train = df_train[["xAttack"]].copy()
    X_test = df_test.drop("xAttack", axis=1).copy()
    Y_test = df_test[["xAttack"]].copy()

    # Encode protocol_type consistently using train mapping
    le_proto = LabelEncoder()
    X_train["protocol_type"] = le_proto.fit_transform(X_train["protocol_type"])
    X_test["protocol_type"] = le_proto.transform(X_test["protocol_type"])

    # Encode target xAttack consistently using train mapping
    le_target = LabelEncoder()
    Y_train["xAttack"] = le_target.fit_transform(Y_train["xAttack"])
    Y_test["xAttack"] = le_target.transform(Y_test["xAttack"])

    return X_train, Y_train, X_test, Y_test, le_target


def build_models() -> dict[str, object]:
    """Instantiate models with modern scikit-learn compatible parameters."""
    return {
        "LinearRegression": LinearRegression(),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
            n_estimators=100,
            learning_rate=1.0,
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=10,
            criterion="entropy",
            max_features="sqrt",
            bootstrap=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=10,
            criterion="gini",
            max_features="sqrt",
            bootstrap=False,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoost": GradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.1,
            n_estimators=200,
            max_features=None,
            random_state=RANDOM_STATE,
        ),
    }


def plot_std_features(std_smallest: pd.Series) -> None:
    """Plot the 10 continuous features with the smallest standard deviation."""
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y_pos = np.arange(len(std_smallest))
    colors = ["#b91c1c" if i == 0 else "#1e3a5f" for i in range(len(std_smallest))]
    bars = ax.barh(y_pos, std_smallest.values, color=colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(std_smallest.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Standard Deviation (Std)", fontsize=9.5, fontweight="bold")
    ax.set_title("10 Fitur Kontinu dengan Standar Deviasi Terkecil", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(0, max(std_smallest.values) * 1.28)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (bar, val) in enumerate(zip(bars, std_smallest.values)):
        label = f"{val:.6f} (dihapus awal)" if i == 0 else f"{val:.6f}"
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, label,
                va="center", fontsize=8.5, fontweight="bold" if i == 0 else "normal",
                color="#b91c1c" if i == 0 else "#1f2937")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "std_smallest_features.png", dpi=300)
    plt.close(fig)


def plot_correlation_heatmap(X_ens: pd.DataFrame) -> None:
    """Plot correlation heatmap of the first 10,000 rows of ensemble-selected features."""
    sample = X_ens.iloc[:10000].astype(float)
    corr = sample.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr,
        ax=ax,
        cmap="YlGnBu",
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6.5},
        linewidths=0.3,
        square=True,
        cbar_kws={"shrink": 0.78},
    )
    ax.set_title("Heatmap Korelasi Fitur Terpilih Ensemble (10.000 Sampel Pertama)", fontsize=11, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "correlation_heatmap.png", dpi=300)
    plt.close(fig)


def plot_model_comparison(results: dict) -> None:
    """Plot accuracy comparison across Stage 1, Stage 2 (stdrop), and Final Stage (cordrop)."""
    models = ["AdaBoost", "RandomForest", "ExtraTrees", "GradientBoost", "MLPClassifier"]
    s1 = [results["first_model"].get(m, np.nan) * 100 for m in models]
    s2 = [results["second_model"].get(m, np.nan) * 100 for m in models]
    s3 = [results["final_model"].get(m, np.nan) * 100 for m in models]

    x = np.arange(len(models))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    b1 = ax.bar(x - w, [v if not np.isnan(v) else 0 for v in s1], w, label="First Model (40 fitur)", color="#0f172a")
    b2 = ax.bar(x, [v if not np.isnan(v) else 0 for v in s2], w, label="Second Model (stdrop, 31 fitur)", color="#2563eb")
    b3 = ax.bar(x + w, [v if not np.isnan(v) else 0 for v in s3], w,
                label=f"Final Model (cordrop, {results['final_feature_count']} fitur)", color="#14b8a6")

    # Hide empty bars for MLP in stages 1 and 2
    b1[-1].set_visible(False)
    b2[-1].set_visible(False)

    all_vals = [v for v in s1 + s2 + s3 if not np.isnan(v)]
    ymin = max(0, min(all_vals) - 4)
    ymax = min(100, max(all_vals) + 4)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, fontweight="bold")
    ax.set_ylabel("Akurasi (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Perbandingan Akurasi Model Klasifikasi per Tahap Seleksi Fitur", fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars, vals in [(b1, s1), (b2, s2), (b3, s3)]:
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.3,
                    f"{val:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                    color="#1f2937",
                )

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], model_name: str) -> None:
    """Plot confusion matrix for the best final classifier."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Prediksi", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Aktual", fontsize=9.5, fontweight="bold")
    ax.set_title(f"Confusion Matrix Final Model Terbaik ({model_name})", fontsize=10.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_best.png", dpi=300)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    print("=== Understanding Intrusion Detection: Re-Implementation ===")
    X_train, Y_train, X_test, Y_test, le_target = load_data()
    y_train = Y_train["xAttack"].values
    y_test = Y_test["xAttack"].values
    class_names = list(le_target.classes_)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Y_train stats -> min={y_train.min()}, max={y_train.max()}, mean={y_train.mean():.6f}, std={y_train.std(ddof=1):.6f}")

    # Stage 1: Standard deviation feature selection
    con_list = [
        "protocol_type", "service", "flag", "land",
        "logged_in", "su_attempted", "is_host_login", "is_guest_login",
    ]
    con_train = X_train.drop(con_list, axis=1)
    std_smallest = con_train.std(axis=0).nsmallest(10)
    print("\n--- 10 Fitur Kontinu dengan Std Terkecil ---")
    print(std_smallest.to_string())
    plot_std_features(std_smallest)

    # Drop num_outbound_cmds (std == 0)
    X_train = X_train.drop(["num_outbound_cmds"], axis=1)
    X_test = X_test.drop(["num_outbound_cmds"], axis=1)

    # Create stdrop subset (31 features)
    stdrop_list = [
        "urgent", "num_shells", "root_shell",
        "num_failed_logins", "num_access_files", "dst_host_srv_diff_host_rate",
        "diff_srv_rate", "dst_host_diff_srv_rate", "wrong_fragment",
    ]
    X_train_stdrop = X_train.drop(stdrop_list, axis=1)
    X_test_stdrop = X_test.drop(stdrop_list, axis=1)

    results: dict = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classes": class_names,
        "train_class_dist": {k: int(v) for k, v in pd.Series(le_target.inverse_transform(y_train)).value_counts().items()},
        "test_class_dist": {k: int(v) for k, v in pd.Series(le_target.inverse_transform(y_test)).value_counts().items()},
        "std_smallest": {k: float(v) for k, v in std_smallest.items()},
        "first_model": {},
        "second_model": {},
        "final_model": {},
        "timings_sec": {},
    }

    # --- FIRST MODEL (40 features) ---
    print("\n--- First Model (40 fitur) ---")
    models_1 = build_models()
    importances = {}
    for name, model in models_1.items():
        ts = time.time()
        model.fit(X_train, y_train)
        score = float(model.score(X_test, y_test))
        elapsed = time.time() - ts
        results["first_model"][name] = score
        results["timings_sec"][f"first_{name}"] = round(elapsed, 2)
        if name == "LinearRegression":
            print(f"LinearRegression (R2): {score:.6f} ({elapsed:.2f}s)")
        else:
            print(f"{name}: {score:.6f} ({score * 100:.2f}%) [{elapsed:.2f}s]")
            importances[name] = model.feature_importances_

    # Stage 2: Ensemble feature selection (top 12 per model, drop duplicates)
    feature_df = pd.DataFrame({
        "features": X_train.columns.values,
        "AdaBoost": importances["AdaBoost"],
        "RandomForest": importances["RandomForest"],
        "ExtraTree": importances["ExtraTrees"],
        "GradientBoost": importances["GradientBoost"],
    })
    top_concat = pd.concat([
        feature_df.nlargest(12, "AdaBoost"),
        feature_df.nlargest(12, "ExtraTree"),
        feature_df.nlargest(12, "GradientBoost"),
        feature_df.nlargest(12, "RandomForest"),
    ]).drop_duplicates()
    selected_features = top_concat["features"].tolist()
    results["ensemble_selected_features"] = selected_features
    results["ensemble_feature_count"] = len(selected_features)
    print(f"\nJumlah fitur terpilih dari Ensemble: {len(selected_features)}")
    print("Fitur:", ", ".join(selected_features))

    # --- SECOND MODEL (stdrop, 31 features) ---
    print("\n--- Second Model (stdrop, 31 fitur) ---")
    models_2 = build_models()
    for name in ["AdaBoost", "RandomForest", "ExtraTrees", "GradientBoost"]:
        model = models_2[name]
        ts = time.time()
        model.fit(X_train_stdrop, y_train)
        score = float(model.score(X_test_stdrop, y_test))
        elapsed = time.time() - ts
        results["second_model"][name] = score
        results["timings_sec"][f"second_{name}"] = round(elapsed, 2)
        print(f"{name}: {score:.6f} ({score * 100:.2f}%) [{elapsed:.2f}s]")

    # Stage 3: Correlation drop
    X_train_ens = X_train[selected_features]
    X_test_ens = X_test[selected_features]
    plot_correlation_heatmap(X_train_ens)

    selected2 = ["flag", "dst_host_serror_rate", "serror_rate"]
    dropped_corr = [c for c in selected2 if c in X_train_ens.columns]
    X_train_cordrop = X_train_ens.drop(columns=dropped_corr)
    X_test_cordrop = X_test_ens.drop(columns=dropped_corr)
    results["dropped_corr_features"] = dropped_corr
    results["final_features"] = X_train_cordrop.columns.tolist()
    results["final_feature_count"] = len(X_train_cordrop.columns)
    print(f"\nFitur dihapus karena korelasi tinggi: {dropped_corr}")
    print(f"Jumlah fitur akhir (cordrop): {len(X_train_cordrop.columns)}")

    # --- FINAL MODEL (cordrop) ---
    print(f"\n--- Final Model (cordrop, {len(X_train_cordrop.columns)} fitur) ---")
    models_3 = build_models()
    final_preds = {}
    for name, model in models_3.items():
        ts = time.time()
        model.fit(X_train_cordrop, y_train)
        score = float(model.score(X_test_cordrop, y_test))
        elapsed = time.time() - ts
        results["final_model"][name] = score
        results["timings_sec"][f"final_{name}"] = round(elapsed, 2)
        if name == "LinearRegression":
            print(f"LinearRegression (R2): {score:.6f} ({elapsed:.2f}s)")
        else:
            print(f"{name}: {score:.6f} ({score * 100:.2f}%) [{elapsed:.2f}s]")
            final_preds[name] = model.predict(X_test_cordrop)

    # MLPClassifier on cordrop (same architecture as original notebook)
    ts = time.time()
    mlp = MLPClassifier(
        hidden_layer_sizes=(1000, 300, 300),
        solver="adam",
        shuffle=False,
        tol=0.0001,
        max_iter=30,
        random_state=RANDOM_STATE,
    )
    mlp.fit(X_train_cordrop, y_train)
    mlp_score = float(mlp.score(X_test_cordrop, y_test))
    mlp_elapsed = time.time() - ts
    results["final_model"]["MLPClassifier"] = mlp_score
    results["timings_sec"]["final_MLPClassifier"] = round(mlp_elapsed, 2)
    final_preds["MLPClassifier"] = mlp.predict(X_test_cordrop)
    print(f"MLPClassifier: {mlp_score:.6f} ({mlp_score * 100:.2f}%) [{mlp_elapsed:.2f}s]")

    # Best final classifier report & confusion matrix
    cls_scores = {k: v for k, v in results["final_model"].items() if k != "LinearRegression"}
    best_model_name = max(cls_scores, key=cls_scores.get)
    results["best_final_model"] = best_model_name
    best_pred = final_preds[best_model_name]
    cls_report = classification_report(y_test, best_pred, target_names=class_names, output_dict=True, zero_division=0)
    results["best_classification_report"] = cls_report

    print(f"\n=== Classification Report: {best_model_name} (Final Model) ===")
    print(classification_report(y_test, best_pred, target_names=class_names, zero_division=0))

    plot_model_comparison(results)
    plot_confusion_matrix(y_test, best_pred, class_names, best_model_name)

    total_time = round(time.time() - t0, 2)
    results["total_runtime_sec"] = total_time
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSelesai dalam {total_time:.2f} detik. Output tersimpan di {OUT_DIR}")


if __name__ == "__main__":
    main()
