import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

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