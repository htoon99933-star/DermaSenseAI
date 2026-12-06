import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    cross_validate,
    RepeatedStratifiedKFold,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    make_scorer,
    recall_score,
)

RANDOM_STATE = 42

SKIN_FILES = [
    ("skinalaysis_labeling_train1.csv", "dark spots(0-5)"),
    ("skinanalysis_valid1.csv", "pigmentation(0-5)"),
]

BASE_COLS = [
    "Acne_Severity (0-5)",
    "blackheads",
    "whiteheads",
    "Open pores (0-5)",
    "Excessive oil (0-5)",
    "Skin irritation (0-5)",
    "Skin sensitivity (0-5)",
    "Redness Severity (0-5)",
    "Fine line around eyes(0-5)",
    "Eye puffiness(0-5)",
    "Dark circles around eyes(0-5)",
    "Wrinkes on forehead(0-5)",
    "Skin elasticity(0-5)(5-not elastic at all)",
    "Dehydration (0-5)(5 very dehydrated)",
    "post acne marks(0-5)",
    "uneven skin(0-5)",
    "freckles(0-5)",
    "Pigmentation_Score (0-5)",
]

ENGINEERED_COLS = [
    "Shine_Oil_Index",
    "Redness_Irritation_Index",
    "Dryness_Index",
    "Acne_Index",
    "Aging_Lines_Index",
    "Oil_vs_Dry_Diff",
    "Dry_vs_Oil_Axis",
    "Dry_Not_Oily",
]

FEATURE_COLS = BASE_COLS + ENGINEERED_COLS


def _make_knn(k_feat, k: int, weights: str = "distance", p: int = 1):
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=k_feat),
        KNeighborsClassifier(n_neighbors=k, weights=weights, p=p),
    )


def _make_svm(k_feat, C: float, kernel: str, gamma="scale", class_weight="balanced"):
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=k_feat),
        SVC(C=C, kernel=kernel, gamma=gamma, class_weight=class_weight,
            random_state=RANDOM_STATE),
    )


def _add_features(df_num: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df_num.index)
    for col in BASE_COLS:
        if col in df_num.columns:
            out[col] = pd.to_numeric(df_num[col], errors="coerce").clip(0, 5)
        else:
            out[col] = np.nan

    out["Shine_Oil_Index"] = (out["Excessive oil (0-5)"] + out["Open pores (0-5)"]) / 2.0
    out["Redness_Irritation_Index"] = (
        out["Redness Severity (0-5)"]
        + out["Skin irritation (0-5)"]
        + out["Skin sensitivity (0-5)"]
    ) / 3.0
    out["Dryness_Index"] = (
        out["Dehydration (0-5)(5 very dehydrated)"]
        + out["Skin elasticity(0-5)(5-not elastic at all)"]
    ) / 2.0
    out["Acne_Index"] = (
        out["Acne_Severity (0-5)"]
        + out["blackheads"]
        + out["whiteheads"]
        + out["post acne marks(0-5)"]
    ) / 4.0
    out["Aging_Lines_Index"] = (
        out["Fine line around eyes(0-5)"] + out["Wrinkes on forehead(0-5)"]
    ) / 2.0
    out["Oil_vs_Dry_Diff"] = (
        out["Excessive oil (0-5)"] - out["Dehydration (0-5)(5 very dehydrated)"]
    )
    out["Dry_vs_Oil_Axis"] = out["Dryness_Index"] - out["Shine_Oil_Index"]
    out["Dry_Not_Oily"] = (
        out["Dehydration (0-5)(5 very dehydrated)"]
        * (5.0 - out["Excessive oil (0-5)"]) / 5.0
    )
    return out[FEATURE_COLS]


def load_dataset():
    frames = []
    missing_before = 0

    for fname, pig_col in SKIN_FILES:
        if not os.path.exists(fname):
            continue
        df = pd.read_csv(fname, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        df = df.dropna(subset=["Image_ID"]).copy()
        df["Skin_Type"] = (
            df["Image_ID"].astype(str).str.split("_").str[0].str.strip().str.lower()
        )
        df = df[df["Skin_Type"].isin(["dry", "normal", "oily"])].copy()

        if "Pigmentation_Score (0-5)" not in df.columns and pig_col in df.columns:
            df["Pigmentation_Score (0-5)"] = df[pig_col]

        sub_num = pd.DataFrame(index=df.index)
        for col in BASE_COLS:
            if col in df.columns:
                sub_num[col] = pd.to_numeric(df[col], errors="coerce")
                missing_before += int(sub_num[col].isna().sum())
            else:
                sub_num[col] = np.nan
                missing_before += int(len(df))

        eng_df = _add_features(sub_num)
        eng_df["Skin_Type"] = df["Skin_Type"].values
        frames.append(eng_df)

    if not frames:
        raise FileNotFoundError("No skin-analysis CSV files found.")

    data = pd.concat(frames, ignore_index=True)
    y = data["Skin_Type"]
    X_raw = data[FEATURE_COLS]
    medians = X_raw.median()
    X = X_raw.fillna(medians)
    return X, y, medians, missing_before


def load_and_train_models():
    X, y, medians, _ = load_dataset()

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=15 / 85,
        random_state=RANDOM_STATE,
        stratify=y_trainval,
    )

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)

    feat_counts = [10, 14, 18, 22, "all"]
    knn_grid = [
        (kf, k, w, p)
        for kf in feat_counts
        for k in (3, 5, 7, 9, 11, 13)
        for w in ("uniform", "distance")
        for p in (1, 2)
    ]
    svm_grid = [
        (kf, c, "linear", "scale")
        for kf in feat_counts
        for c in (0.05, 0.1, 0.25, 0.5, 1.0)
    ] + [
        (kf, c, "rbf", g)
        for kf in feat_counts
        for c in (0.5, 1.0, 5.0, 10.0)
        for g in ("scale", 0.01, 0.03)
    ]

    print(f"Searching KNN settings ({len(knn_grid)})...", flush=True)
    knn_cv_scores = {}
    for i, params in enumerate(knn_grid, 1):
        knn_cv_scores[params] = float(
            cross_val_score(_make_knn(*params), X_trainval, y_trainval, cv=cv).mean() * 100
        )
        if i % 20 == 0:
            print(f"  KNN {i}/{len(knn_grid)}", flush=True)

    print(f"Searching SVM settings ({len(svm_grid)})...", flush=True)
    svm_cv_scores = {}
    for i, params in enumerate(svm_grid, 1):
        svm_cv_scores[params] = float(
            cross_val_score(_make_svm(*params), X_trainval, y_trainval, cv=cv).mean() * 100
        )
        if i % 20 == 0:
            print(f"  SVM {i}/{len(svm_grid)}", flush=True)

    best_knn_params = max(
        knn_cv_scores,
        key=lambda prm: (knn_cv_scores[prm], prm[2] == "distance", -abs(prm[1] - 7)),
    )
    best_svm_params = max(
        svm_cv_scores,
        key=lambda prm: (svm_cv_scores[prm], prm[2] == "linear", -abs(prm[1] - 0.5)),
    )

    knn_model = _make_knn(*best_knn_params).fit(X_train, y_train)
    svm_model = _make_svm(*best_svm_params).fit(X_train, y_train)

    selected_svm_features = [
        str(col)
        for col in np.array(FEATURE_COLS)[svm_model.named_steps["selectkbest"].get_support()]
    ]

    test_acc = {
        "KNN": round(float(accuracy_score(y_test, knn_model.predict(X_test)) * 100), 2),
        "SVM": round(float(accuracy_score(y_test, svm_model.predict(X_test)) * 100), 2),
    }

    return {
        "feature_cols": FEATURE_COLS,
        "selected_svm_features": selected_svm_features,
        "knn_model": knn_model,
        "svm_model": svm_model,
        "best_k": best_knn_params[1],
        "best_knn": {
            "top_features": best_knn_params[0],
            "n_neighbors": best_knn_params[1],
            "weights": best_knn_params[2],
            "p": best_knn_params[3],
        },
        "best_svm": {
            "top_features": best_svm_params[0],
            "C": best_svm_params[1],
            "kernel": best_svm_params[2],
            "gamma": best_svm_params[3],
        },
        "cv_accuracy": {
            "KNN": round(knn_cv_scores[best_knn_params], 2),
            "SVM": round(svm_cv_scores[best_svm_params], 2),
        },
        "test_accuracy": test_acc,
        "medians": medians.to_dict(),
    }


BUNDLE = load_and_train_models()


def predict_skin_type(features_dict: dict, model_name: str = "SVM") -> dict:
    base_input = {}
    for col in BASE_COLS:
        val = features_dict.get(col, BUNDLE["medians"].get(col, 0.0))
        try:
            num_val = float(val)
        except (TypeError, ValueError):
            num_val = float(BUNDLE["medians"].get(col, 0.0))
        base_input[col] = num_val

    row_df = _add_features(pd.DataFrame([base_input]))
    row_df = row_df.fillna(BUNDLE["medians"])

    chosen = model_name.upper()
    if chosen == "KNN":
        pred = BUNDLE["knn_model"].predict(row_df)[0]
    else:
        chosen = "SVM"
        pred = BUNDLE["svm_model"].predict(row_df)[0]

    return {
        "model_used": chosen,
        "predicted_skin_type": str(pred),
        "inputs": row_df.iloc[0].to_dict(),
    }


if __name__ == "__main__":
    SHOW_PLOTS = True
    if not SHOW_PLOTS:
        matplotlib.use("Agg")

    OUT_DIR = "outputs"
    os.makedirs(OUT_DIR, exist_ok=True)

    X, y, medians, missing_before = load_dataset()
    class_names = sorted(y.unique())

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=15 / 85,
        random_state=RANDOM_STATE,
        stratify=y_trainval,
    )

    knn_cfg = (
        BUNDLE["best_knn"]["top_features"],
        BUNDLE["best_knn"]["n_neighbors"],
        BUNDLE["best_knn"]["weights"],
        BUNDLE["best_knn"]["p"],
    )
    svm_cfg = (
        BUNDLE["best_svm"]["top_features"],
        BUNDLE["best_svm"]["C"],
        BUNDLE["best_svm"]["kernel"],
        BUNDLE["best_svm"]["gamma"],
    )

    knn_val_acc = accuracy_score(y_val, BUNDLE["knn_model"].predict(X_val)) * 100
    svm_val_acc = accuracy_score(y_val, BUNDLE["svm_model"].predict(X_val)) * 100

    print("=" * 60)
    print(
        f" Total samples: {len(X)} | Total features: {len(FEATURE_COLS)} "
        f"| Missing values before imputation: {missing_before}"
    )
    print(" Class distribution:", y.value_counts().to_dict())
    print("=" * 60)
    print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
    print("=" * 60)
    print(
        f"-> Selected KNN: top_features={knn_cfg[0]}, k={knn_cfg[1]}, "
        f"weights={knn_cfg[2]}, p={knn_cfg[3]}"
    )
    print(
        f"-> Selected SVM: top_features={svm_cfg[0]}, C={svm_cfg[1]}, "
        f"kernel={svm_cfg[2]}, gamma={svm_cfg[3]}"
    )
    print("-> Top informative features kept for SVM:", BUNDLE["selected_svm_features"])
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

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    cv_knn = cross_val_score(_make_knn(*knn_cfg), X_trainval, y_trainval, cv=cv)
    cv_svm = cross_val_score(_make_svm(*svm_cfg), X_trainval, y_trainval, cv=cv)
    print("Repeated 5-Fold CV on train+val (mean +/- std):")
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
                    X_train,
                    y_train,
                    train_size=n_sub,
                    random_state=RANDOM_STATE + r,
                    stratify=y_train,
                )
            else:
                Xs, ys = X_train, y_train
            k_eff = max(1, min(knn_cfg[1], len(Xs)))
            accs_k.append(
                accuracy_score(
                    y_test,
                    _make_knn(knn_cfg[0], k_eff, knn_cfg[2], knn_cfg[3]).fit(Xs, ys).predict(X_test),
                )
                * 100
            )
            accs_s.append(
                accuracy_score(y_test, _make_svm(*svm_cfg).fit(Xs, ys).predict(X_test)) * 100
            )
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
            X_noisy = pd.DataFrame(X_test.values + noise, columns=FEATURE_COLS)
            accs_k.append(accuracy_score(y_test, BUNDLE["knn_model"].predict(X_noisy)) * 100)
            accs_s.append(accuracy_score(y_test, BUNDLE["svm_model"].predict(X_noisy)) * 100)
        nz["KNN"].append(np.mean(accs_k))
        nz["SVM"].append(np.mean(accs_s))
        print(f"  noise x{lvl:<4} -> KNN {nz['KNN'][-1]:.2f} | SVM {nz['SVM'][-1]:.2f}")
    print("=" * 60)
    print(" Pipeline Execution Completed Successfully.")

    # مقارنة نماذج إضافية (قبل الرسومات حتى تظهر النتائج بدون انتظار النوافذ)
    print("=" * 60)
    print("Extra models (Repeated CV on train+val):")
    dry_recall = make_scorer(recall_score, labels=["dry"], average="macro")
    candidates = {
        "SVM (current)": _make_svm(*svm_cfg),
        "KNN (current)": _make_knn(*knn_cfg),
        "LogReg C=0.1": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "LogReg C=1": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    }
    for nm, mdl in candidates.items():
        r = cross_validate(
            mdl, X_trainval, y_trainval, cv=cv,
            scoring={"acc": "accuracy", "dry": dry_recall},
        )
        print(f"  {nm:<16} acc {r['test_acc'].mean() * 100:5.2f}% | dry recall {r['test_dry'].mean() * 100:5.2f}%")
    print("=" * 60)

    soft_pink = LinearSegmentedColormap.from_list(
        "soft_pink", ["#fff0f3", "#ffccd5", "#ffb3c6", "#ff8fa3"]
    )
    PINK, PURPLE = "#ffb3c6", "#d8b4fe"

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ("KNN", "SVM")):
        cm = confusion_matrix(y_test, results[name]["preds"], labels=class_names)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=soft_pink,
            cbar=False,
            linewidths=0.5,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(f"{name} Confusion Matrix", fontsize=13)
        ax.set_xlabel("Predicted Labels")
        ax.set_ylabel("True Labels")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrices.png", dpi=200)
    if SHOW_PLOTS:
        plt.show()

    labels = ["Validation", "Test", "Repeated CV"]
    knn_vals = [knn_val_acc, results["KNN"]["acc"], cv_knn.mean() * 100]
    svm_vals = [svm_val_acc, results["SVM"]["acc"], cv_svm.mean() * 100]
    x = np.arange(len(labels))
    w = 0.35
    plt.figure(figsize=(8, 5))
    b1 = plt.bar(x - w / 2, knn_vals, w, label="KNN", color=PINK)
    b2 = plt.bar(x + w / 2, svm_vals, w, label="SVM", color=PURPLE)
    for bars in (b1, b2):
        for b in bars:
            plt.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.5,
                f"{b.get_height():.2f}%",
                ha="center",
                fontsize=9,
            )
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
