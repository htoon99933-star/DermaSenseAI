import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

RANDOM_STATE = 42

SKIN_FILES = [
    "skinalaysis_labeling_train1.csv",
    "skinanalysis_valid1.csv",
]


def _make_knn(k: int):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def _make_svm(C: float, kernel: str):
    return make_pipeline(StandardScaler(), SVC(C=C, kernel=kernel, random_state=RANDOM_STATE))


def load_and_train_models():
    frames = []
    for name in SKIN_FILES:
        if not os.path.exists(name):
            continue
        df = pd.read_csv(name, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        frames.append(df)

    if not frames:
        raise FileNotFoundError("No skin-analysis CSV files found.")

    common_cols = list(frames[0].columns)
    for df in frames[1:]:
        common_cols = [c for c in common_cols if c in df.columns]

    data = pd.concat([df[common_cols] for df in frames], ignore_index=True)
    data = data.dropna(subset=["Image_ID"])
    data["Skin_Type"] = data["Image_ID"].astype(str).str.split("_").str[0].str.strip().str.lower()
    data = data[data["Skin_Type"].isin(["dry", "normal", "oily"])]

    ignore_cols = {"Number", "Image_ID", "Skin_Type"}
    feature_cols = [c for c in data.columns if c not in ignore_cols]

    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = data["Skin_Type"]

    medians = X.median()
    X = X.fillna(medians)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=15 / 85,
        random_state=RANDOM_STATE, stratify=y_trainval
    )

    knn_grid = [1, 3, 5, 7, 9, 11, 15]
    svm_grid = [(C, k) for C in (0.1, 1, 10) for k in ("linear", "rbf")]

    knn_val = {
        k: accuracy_score(y_val, _make_knn(k).fit(X_train, y_train).predict(X_val)) * 100
        for k in knn_grid
    }
    svm_val = {
        (C, k): accuracy_score(y_val, _make_svm(C, k).fit(X_train, y_train).predict(X_val)) * 100
        for C, k in svm_grid
    }

    best_k = max(knn_val, key=lambda k: (knn_val[k], -abs(k - 5)))
    best_svm = max(svm_val, key=lambda p: (svm_val[p], p[1] == "rbf", -abs(p[0] - 1)))

    knn_model = _make_knn(best_k).fit(X_train, y_train)
    svm_model = _make_svm(*best_svm).fit(X_train, y_train)

    test_acc = {
        "KNN": round(accuracy_score(y_test, knn_model.predict(X_test)) * 100, 2),
        "SVM": round(accuracy_score(y_test, svm_model.predict(X_test)) * 100, 2),
    }

    return {
        "feature_cols": feature_cols,
        "knn_model": knn_model,
        "svm_model": svm_model,
        "best_k": best_k,
        "best_svm": {"C": best_svm[0], "kernel": best_svm[1]},
        "test_accuracy": test_acc,
        "medians": medians.to_dict(),
    }


BUNDLE = load_and_train_models()


def predict_skin_type(features_dict: dict, model_name: str = "SVM") -> dict:
    feature_cols = BUNDLE["feature_cols"]
    row_data = {col: float(features_dict.get(col, BUNDLE["medians"].get(col, 0.0))) for col in feature_cols}
    row = pd.DataFrame([row_data], columns=feature_cols)
    row = row.fillna(BUNDLE["medians"])

    chosen = model_name.upper()
    if chosen == "KNN":
        pred = BUNDLE["knn_model"].predict(row)[0]
    else:
        chosen = "SVM"
        pred = BUNDLE["svm_model"].predict(row)[0]

    return {
        "model_used": chosen,
        "predicted_skin_type": str(pred),
        "inputs": row_data,
    }


if __name__ == "__main__":
    SHOW_PLOTS = True
    if not SHOW_PLOTS:
        matplotlib.use("Agg")

    OUT_DIR = "outputs"
    os.makedirs(OUT_DIR, exist_ok=True)

    frames = []
    for name in SKIN_FILES:
        if not os.path.exists(name):
            continue
        df = pd.read_csv(name, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        frames.append(df)

    common_cols = list(frames[0].columns)
    for df in frames[1:]:
        common_cols = [c for c in common_cols if c in df.columns]

    data = pd.concat([df[common_cols] for df in frames], ignore_index=True)
    missing_before = int(
        data.drop(columns=[c for c in ["Number", "Image_ID"] if c in data.columns])
        .apply(pd.to_numeric, errors="coerce")
        .isna()
        .sum()
        .sum()
    )
    data = data.dropna(subset=["Image_ID"])
    data["Skin_Type"] = data["Image_ID"].astype(str).str.split("_").str[0].str.strip().str.lower()
    data = data[data["Skin_Type"].isin(["dry", "normal", "oily"])]

    feature_cols = BUNDLE["feature_cols"]
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = data["Skin_Type"]
    X = X.fillna(X.median())
    class_names = sorted(y.unique())

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=15 / 85,
        random_state=RANDOM_STATE, stratify=y_trainval
    )

    knn_grid = [1, 3, 5, 7, 9, 11, 15]
    svm_grid = [(C, k) for C in (0.1, 1, 10) for k in ("linear", "rbf")]

    knn_val_raw = {
        k: accuracy_score(y_val, _make_knn(k).fit(X_train, y_train).predict(X_val)) * 100
        for k in knn_grid
    }
    svm_val_raw = {
        (c, kn): accuracy_score(y_val, _make_svm(c, kn).fit(X_train, y_train).predict(X_val)) * 100
        for (c, kn) in svm_grid
    }

    best_k = BUNDLE["best_k"]
    best_svm = (BUNDLE["best_svm"]["C"], BUNDLE["best_svm"]["kernel"])

    print("=" * 60)
    print(f" Total samples: {len(X)} | Features count: {len(feature_cols)} | Missing values before imputation: {missing_before}")
    print(" Class distribution:", y.value_counts().to_dict())
    print("=" * 60)
    print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
    print("=" * 60)
    print("Validation accuracy (KNN):", {k: round(v, 2) for k, v in knn_val_raw.items()})
    print("Validation accuracy (SVM):", {f"C={c},{kn}": round(v, 2) for (c, kn), v in svm_val_raw.items()})
    print(f"-> Selected KNN: k={best_k} | Selected SVM: C={best_svm[0]}, kernel={best_svm[1]}")
    print("=" * 60)

    results = {}
    for name, model in (("KNN", BUNDLE["knn_model"]), ("SVM", BUNDLE["svm_model"])):
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds) * 100
        results[name] = {"preds": preds, "acc": acc}
        print(f"\n[{name}] Test Accuracy: {acc:.2f}%")
        print("Confusion Matrix (rows=true, cols=predicted):")
        print(confusion_matrix(y_test, preds, labels=class_names))
        print(classification_report(y_test, preds, labels=class_names, zero_division=0))
        print("=" * 60)

    cv_knn = cross_val_score(_make_knn(best_k), X, y, cv=5)
    cv_svm = cross_val_score(_make_svm(*best_svm), X, y, cv=5)
    print("5-Fold Cross-Validation Accuracy (mean +/- std):")
    print(f"  KNN: {cv_knn.mean() * 100:.2f}% +/- {cv_knn.std() * 100:.2f}")
    print(f"  SVM: {cv_svm.mean() * 100:.2f}% +/- {cv_svm.std() * 100:.2f}")
    print("=" * 60)

    N_REPEATS = 10
    fractions = [0.05, 0.1, 0.3, 0.5, 1.0]
    lc = {"KNN": [], "SVM": []}
    n_classes = len(np.unique(y_train))
    print(f"Learning curve (mean test accuracy %, {N_REPEATS} random subsets):")
    for frac in fractions:
        accs_k, accs_s = [], []
        reps = 1 if frac == 1.0 else N_REPEATS
        for r in range(reps):
            if frac < 1.0:
                n_sub = max(n_classes, int(np.floor(len(X_train) * frac)))
                Xs, _, ys, _ = train_test_split(
                    X_train, y_train, train_size=n_sub, random_state=RANDOM_STATE + r, stratify=y_train
                )
            else:
                Xs, ys = X_train, y_train
            accs_k.append(accuracy_score(y_test, _make_knn(best_k).fit(Xs, ys).predict(X_test)) * 100)
            accs_s.append(accuracy_score(y_test, _make_svm(*best_svm).fit(Xs, ys).predict(X_test)) * 100)
        lc["KNN"].append(np.mean(accs_k))
        lc["SVM"].append(np.mean(accs_s))
        n = max(n_classes, int(np.floor(len(X_train) * frac))) if frac < 1.0 else len(X_train)
        print(f"  {int(frac * 100):>3}% ({n} samples) -> KNN {lc['KNN'][-1]:.2f} | SVM {lc['SVM'][-1]:.2f}")

    noise_levels = [0.0, 0.25, 0.5, 1.0, 1.5]
    nz = {"KNN": [], "SVM": []}
    feat_std = X_train.std().values
    print(f"Noise robustness (mean test accuracy %, {N_REPEATS} noise draws):")
    for lvl in noise_levels:
        accs_k, accs_s = [], []
        reps = 1 if lvl == 0.0 else N_REPEATS
        for r in range(reps):
            rng = np.random.RandomState(RANDOM_STATE + r)
            noise = rng.normal(0, 1, X_test.shape) * feat_std * lvl
            X_noisy = pd.DataFrame(X_test.values + noise, columns=feature_cols)
            accs_k.append(accuracy_score(y_test, BUNDLE["knn_model"].predict(X_noisy)) * 100)
            accs_s.append(accuracy_score(y_test, BUNDLE["svm_model"].predict(X_noisy)) * 100)
        nz["KNN"].append(np.mean(accs_k))
        nz["SVM"].append(np.mean(accs_s))
        print(f"  noise x{lvl:<4} -> KNN {nz['KNN'][-1]:.2f} | SVM {nz['SVM'][-1]:.2f}")
    print("=" * 60)
    print(" Pipeline Execution Completed Successfully.")

    soft_pink = LinearSegmentedColormap.from_list(
        "soft_pink", ["#fff0f3", "#ffccd5", "#ffb3c6", "#ff8fa3"]
    )
    PINK, PURPLE = "#ffb3c6", "#d8b4fe"

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ("KNN", "SVM")):
        cm = confusion_matrix(y_test, results[name]["preds"], labels=class_names)
        sns.heatmap(cm, annot=True, fmt="d", cmap=soft_pink, cbar=False, linewidths=0.5,
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(f"{name} Confusion Matrix", fontsize=13)
        ax.set_xlabel("Predicted Labels")
        ax.set_ylabel("True Labels")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrices.png", dpi=200)
    if SHOW_PLOTS:
        plt.show()

    labels = ["Validation", "Test", "5-Fold CV"]
    knn_vals = [knn_val_raw[best_k], results["KNN"]["acc"], cv_knn.mean() * 100]
    svm_vals = [svm_val_raw[best_svm], results["SVM"]["acc"], cv_svm.mean() * 100]
    x = np.arange(len(labels))
    w = 0.35
    plt.figure(figsize=(8, 5))
    b1 = plt.bar(x - w / 2, knn_vals, w, label="KNN", color=PINK)
    b2 = plt.bar(x + w / 2, svm_vals, w, label="SVM", color=PURPLE)
    for bars in (b1, b2):
        for b in bars:
            plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                     f"{b.get_height():.2f}%", ha="center", fontsize=9)
    plt.xticks(x, labels)
    plt.ylim(0, 115)
    plt.ylabel("Accuracy (%)")
    plt.title("Model Accuracy Comparison")
    plt.legend(loc="lower center", ncol=2)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/accuracy_comparison.png", dpi=200)
    if SHOW_PLOTS:
        plt.show()

    plt.figure(figsize=(7, 5))
    plt.plot([f * 100 for f in fractions], lc["KNN"], marker="o", color="#ff8fa3", label="KNN")
    plt.plot([f * 100 for f in fractions], lc["SVM"], marker="s", color="#b388eb", label="SVM")
    plt.xlabel("Training data used (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Learning Curve: KNN vs SVM")
    plt.ylim(0, 105)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/learning_curve.png", dpi=200)
    if SHOW_PLOTS:
        plt.show()

    plt.figure(figsize=(7, 5))
    plt.plot(noise_levels, nz["KNN"], marker="o", color="#ff8fa3", label="KNN")
    plt.plot(noise_levels, nz["SVM"], marker="s", color="#b388eb", label="SVM")
    plt.xlabel("Noise level (x feature std)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Robustness to Noise: KNN vs SVM")
    plt.ylim(0, 105)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/noise_robustness.png", dpi=200)
    if SHOW_PLOTS:
        plt.show()

    print(f"Figures saved in ./{OUT_DIR}/")
