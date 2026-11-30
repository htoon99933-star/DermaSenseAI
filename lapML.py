# ==============================================================================
# DermaSenseAI - Improved Pipeline (CSC 418)
# Fixes: validation set used for tuning, leak-free CV (Pipeline), labeled
# confusion matrices for both models, extra experiments to compare KNN vs SVM
# ==============================================================================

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
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Set to False if you only want the printed results without opening windows
SHOW_PLOTS = True
if not SHOW_PLOTS:
    matplotlib.use("Agg")

RANDOM_STATE = 42
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
# ------------------------------------------------------------------------------
# Step 1: Load skin-analysis data (only files containing Image_ID & 0-5 scores)
# ------------------------------------------------------------------------------
skin_files = [
    "skinalaysis_labeling_train1.csv",
    "skinanalysis_valid1.csv",
]

frames = []
for name in skin_files:
    if not os.path.exists(name):
        print(f"[warning] file not found: {name}")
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
# ------------------------------------------------------------------------------
# Step 2: Cleaning & preprocessing
# ------------------------------------------------------------------------------
data = data.dropna(subset=["Image_ID"])
data["Skin_Type"] = data["Image_ID"].astype(str).str.split("_").str[0].str.strip().str.lower()
data = data[data["Skin_Type"].isin(["dry", "normal", "oily"])]

ignore_cols = {"Number", "Image_ID", "Skin_Type"}
feature_cols = [c for c in data.columns if c not in ignore_cols]

X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
y = data["Skin_Type"]

print("=" * 60)
print(f" Total samples: {len(X)} | Features count: {len(feature_cols)} | Missing values before imputation: {int(X.isna().sum().sum())}")
print(" Class distribution:", y.value_counts().to_dict())
print("=" * 60)

X = X.fillna(X.median())  # median imputation

class_names = sorted(y.unique())  # ['dry', 'normal', 'oily']

# ------------------------------------------------------------------------------
# Step 3: Train / Validation / Test split (70 / 15 / 15), stratified
# ------------------------------------------------------------------------------
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=15 / 85,
    random_state=RANDOM_STATE, stratify=y_trainval
)
print(f"Train: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")
print("=" * 60)


# ------------------------------------------------------------------------------
# Step 4: Hyperparameter tuning on the VALIDATION set
# (scaler lives inside the pipeline, so it is fit on training data only)
# ------------------------------------------------------------------------------
def make_knn(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def make_svm(C, kernel):
    return make_pipeline(StandardScaler(), SVC(C=C, kernel=kernel, random_state=RANDOM_STATE))


knn_grid = [1, 3, 5, 7, 9, 11, 15]
svm_grid = [(C, k) for C in (0.1, 1, 10) for k in ("linear", "rbf")]

knn_val = {}
for k in knn_grid:
    m = make_knn(k).fit(X_train, y_train)
    knn_val[k] = accuracy_score(y_val, m.predict(X_val)) * 100

svm_val = {}
for C, kernel in svm_grid:
    m = make_svm(C, kernel).fit(X_train, y_train)
    svm_val[(C, kernel)] = accuracy_score(y_val, m.predict(X_val)) * 100

# On ties, prefer standard defaults: k closest to 5, RBF kernel, C closest to 1
best_k = max(knn_val, key=lambda k: (knn_val[k], -abs(k - 5)))
best_svm = max(svm_val, key=lambda p: (svm_val[p], p[1] == "rbf", -abs(p[0] - 1)))

print("Validation accuracy (KNN):", {k: round(v, 2) for k, v in knn_val.items()})
print("Validation accuracy (SVM):", {f"C={c},{kn}": round(v, 2) for (c, kn), v in svm_val.items()})
print(f"-> Selected KNN: k={best_k} | Selected SVM: C={best_svm[0]}, kernel={best_svm[1]}")
print("=" * 60)

# Final models: train on the training set with the selected hyperparameters
knn_model = make_knn(best_k).fit(X_train, y_train)
svm_model = make_svm(*best_svm).fit(X_train, y_train)

# ------------------------------------------------------------------------------
# Step 5: Final evaluation on the TEST set
# ------------------------------------------------------------------------------
results = {}
for name, model in (("KNN", knn_model), ("SVM", svm_model)):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds) * 100
    results[name] = {"preds": preds, "acc": acc}
    print(f"\n[{name}] Test Accuracy: {acc:.2f}%")
    print("Confusion Matrix (rows=true, cols=predicted):")
    print(confusion_matrix(y_test, preds, labels=class_names))
    print(classification_report(y_test, preds, labels=class_names, zero_division=0))
    print("=" * 60)

# ------------------------------------------------------------------------------
# Step 6: 5-fold cross-validation (leak-free thanks to the Pipeline)
# ------------------------------------------------------------------------------
cv_knn = cross_val_score(make_knn(best_k), X, y, cv=5)
cv_svm = cross_val_score(make_svm(*best_svm), X, y, cv=5)
print("5-Fold Cross-Validation Accuracy (mean +/- std):")
print(f"  KNN: {cv_knn.mean() * 100:.2f}% +/- {cv_knn.std() * 100:.2f}")
print(f"  SVM: {cv_svm.mean() * 100:.2f}% +/- {cv_svm.std() * 100:.2f}")
print("=" * 60)

# ------------------------------------------------------------------------------
# Step 7: Extra experiments to compare the two models
# 7a) Learning curve: use only a fraction of the training data
# 7b) Noise robustness: add Gaussian noise to the test features
# (each experiment is repeated 10 times and averaged)
# ------------------------------------------------------------------------------
N_REPEATS = 10  # repeat random experiments and average to reduce randomness

fractions = [0.05, 0.1, 0.3, 0.5, 1.0]
lc = {"KNN": [], "SVM": []}
n_classes = len(np.unique(y_train))

for frac in fractions:
    accs = {"KNN": [], "SVM": []}
    reps = 1 if frac == 1.0 else N_REPEATS
    for r in range(reps):
        if frac < 1.0:
            n_sub = max(n_classes, int(np.floor(len(X_train) * frac)))
            Xs, _, ys, _ = train_test_split(
                X_train, y_train, train_size=n_sub, random_state=RANDOM_STATE + r, stratify=y_train
            )
        else:
            Xs, ys = X_train, y_train
        accs["KNN"].append(accuracy_score(y_test, make_knn(best_k).fit(Xs, ys).predict(X_test)) * 100)
        accs["SVM"].append(accuracy_score(y_test, make_svm(*best_svm).fit(Xs, ys).predict(X_test)) * 100)
    lc["KNN"].append(np.mean(accs["KNN"]))
    lc["SVM"].append(np.mean(accs["SVM"]))

noise_levels = [0.0, 0.25, 0.5, 1.0, 1.5]  # multiples of each feature's std
nz = {"KNN": [], "SVM": []}
feat_std = X_train.std().values
for lvl in noise_levels:
    accs = {"KNN": [], "SVM": []}
    reps = 1 if lvl == 0.0 else N_REPEATS
    for r in range(reps):
        rng = np.random.RandomState(RANDOM_STATE + r)
        noise = rng.normal(0, 1, X_test.shape) * feat_std * lvl
        X_noisy = pd.DataFrame(X_test.values + noise, columns=feature_cols)
        accs["KNN"].append(accuracy_score(y_test, knn_model.predict(X_noisy)) * 100)
        accs["SVM"].append(accuracy_score(y_test, svm_model.predict(X_noisy)) * 100)
    nz["KNN"].append(np.mean(accs["KNN"]))
    nz["SVM"].append(np.mean(accs["SVM"]))

print(f"Learning curve (mean test accuracy %, {N_REPEATS} random subsets):")
for i, frac in enumerate(fractions):
    n = max(n_classes, int(np.floor(len(X_train) * frac))) if frac < 1.0 else len(X_train)
    print(f"  {int(frac * 100):>3}% ({n} samples) -> KNN {lc['KNN'][i]:.2f} | SVM {lc['SVM'][i]:.2f}")
print(f"Noise robustness (mean test accuracy %, {N_REPEATS} noise draws):")
for i, lvl in enumerate(noise_levels):
    print(f"  noise x{lvl:<4} -> KNN {nz['KNN'][i]:.2f} | SVM {nz['SVM'][i]:.2f}")
print("=" * 60)
print(" Pipeline Execution Completed Successfully.")

# ------------------------------------------------------------------------------
# Step 8: Visualizations (saved to ./outputs and shown on screen)
# ------------------------------------------------------------------------------
soft_pink = LinearSegmentedColormap.from_list(
    "soft_pink", ["#fff0f3", "#ffccd5", "#ffb3c6", "#ff8fa3"]
)
PINK, PURPLE = "#ffb3c6", "#d8b4fe"

# 1) Confusion matrices for BOTH models, with class names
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
if SHOW_PLOTS: plt.show()

# 2) Accuracy comparison: validation, test, and cross-validation
labels = ["Validation", "Test", "5-Fold CV"]
knn_vals = [knn_val[best_k], results["KNN"]["acc"], cv_knn.mean() * 100]
svm_vals = [svm_val[best_svm], results["SVM"]["acc"], cv_svm.mean() * 100]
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
if SHOW_PLOTS: plt.show()

# 3) Learning curve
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
if SHOW_PLOTS: plt.show()

# 4) Noise robustness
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
if SHOW_PLOTS: plt.show()

print(f"Figures saved in ./{OUT_DIR}/")