"""
Huấn luyện và đánh giá 4 mô hình phân loại khối u vú (lành tính / ác tính).

Quy trình (giống một đồ án Học máy chuẩn):
    1. Nạp dữ liệu Wisconsin Breast Cancer (có sẵn trong scikit-learn, không cần tải)
    2. Khám phá dữ liệu (EDA) và lưu biểu đồ
    3. Chia Train/Test có phân tầng (stratify) TRƯỚC khi chuẩn hóa -> tránh rò rỉ dữ liệu
    4. Huấn luyện 4 mô hình bằng Pipeline: Logistic Regression, Decision Tree (CART),
       Random Forest, SVM. Chọn siêu tham số bằng GridSearchCV (5-fold CV) trên tập Train
    5. Đánh giá trên tập Test: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
    6. Lưu mô hình (.joblib), bảng kết quả (.csv) và biểu đồ (.png)

Chạy:  python src/train.py
"""
import os
from pathlib import Path

os.environ.setdefault("PYTHONWARNINGS", "ignore")  # ẩn cảnh báo của SVC(probability) cho gọn log

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB = ROOT / "outputs" / "tables"
OUT_MOD = ROOT / "outputs" / "models"
for p in (OUT_FIG, OUT_TAB, OUT_MOD, ROOT / "data"):
    p.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.unicode_minus"] = False

# Nhãn gốc của sklearn: 0 = malignant (ác tính), 1 = benign (lành tính).
# Để dễ đọc kết quả, đổi thành: 1 = ÁC TÍNH (lớp cần phát hiện), 0 = LÀNH TÍNH.
TEN_LOP = {0: "Lành tính", 1: "Ác tính"}


def nap_du_lieu():
    raw = load_breast_cancer(as_frame=True)
    X = raw.data.copy()
    y = (raw.target == 0).astype(int)  # 1 = ác tính
    y.name = "ac_tinh"
    df = X.copy()
    df["ac_tinh"] = y
    df.to_csv(ROOT / "data" / "breast_cancer.csv", index=False)
    return X, y


def eda(X, y):
    # 1) Phân bố nhãn
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    dem = y.map(TEN_LOP).value_counts()
    ax.bar(dem.index, dem.values, color=["#3b82f6", "#ef4444"])
    for i, v in enumerate(dem.values):
        ax.text(i, v + 4, f"{v} ({v / len(y):.1%})", ha="center")
    ax.set_title("Phân bố nhãn trong dữ liệu")
    ax.set_ylabel("Số mẫu")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_phan_bo_nhan.png")
    plt.close(fig)

    # 2) Ma trận tương quan của 10 đặc trưng 'mean'
    cot_mean = [c for c in X.columns if c.startswith("mean ")]
    corr = X[cot_mean].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cot_mean)), [c.replace("mean ", "") for c in cot_mean], rotation=60, ha="right")
    ax.set_yticks(range(len(cot_mean)), [c.replace("mean ", "") for c in cot_mean])
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Tương quan giữa các đặc trưng trung bình")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_ma_tran_tuong_quan.png")
    plt.close(fig)

    # 3) Boxplot 4 đặc trưng tiêu biểu theo nhãn
    tieu_bieu = ["mean radius", "mean texture", "mean concavity", "mean area"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
    for ax, c in zip(axes, tieu_bieu):
        ax.boxplot([X.loc[y == 0, c], X.loc[y == 1, c]], tick_labels=["Lành", "Ác"])
        ax.set_title(c)
    fig.suptitle("So sánh đặc trưng giữa hai nhóm")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_boxplot_dac_trung.png")
    plt.close(fig)

    # Bảng kiểm tra chất lượng dữ liệu
    chat_luong = pd.DataFrame(
        {
            "so_mau": [len(X)],
            "so_dac_trung": [X.shape[1]],
            "o_thieu": [int(X.isna().sum().sum())],
            "dong_trung_lap": [int(X.duplicated().sum())],
            "ti_le_ac_tinh": [round(float(y.mean()), 4)],
        }
    )
    chat_luong.to_csv(OUT_TAB / "01_kiem_tra_chat_luong_du_lieu.csv", index=False, encoding="utf-8-sig")
    X.describe().T.round(3).to_csv(OUT_TAB / "01_thong_ke_mo_ta.csv", encoding="utf-8-sig")


def tao_mo_hinh():
    """Mỗi mô hình = (pipeline, lưới siêu tham số). Chuẩn hóa nằm TRONG pipeline nên chỉ fit trên Train."""
    return {
        "Logistic Regression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]),
            {"clf__C": [0.01, 0.1, 1, 10, 100]},
        ),
        "Decision Tree (CART)": (
            Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {"clf__max_depth": [2, 3, 4, 5, 6, 8], "clf__min_samples_leaf": [1, 5, 10]},
        ),
        "Random Forest": (
            Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 3]},
        ),
        "SVM (RBF)": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))]),
            {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]},
        ),
    }


def main():
    X, y = nap_du_lieu()
    eda(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, ti le ac tinh train/test = {y_train.mean():.3f}/{y_test.mean():.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    ket_qua, cau_hinh, da_huan_luyen = [], [], {}

    for ten, (pipe, luoi) in tao_mo_hinh().items():
        gs = GridSearchCV(pipe, luoi, cv=cv, scoring="recall", n_jobs=-1)
        # scoring = recall của lớp ác tính: bỏ sót ca ác tính nguy hiểm hơn báo nhầm
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        da_huan_luyen[ten] = best

        pred = best.predict(X_test)
        proba = best.predict_proba(X_test)[:, 1]
        ket_qua.append(
            {
                "Mo_Hinh": ten,
                "CV_Recall_Train": round(gs.best_score_, 4),
                "Test_Accuracy": round(accuracy_score(y_test, pred), 4),
                "Test_Precision": round(precision_score(y_test, pred), 4),
                "Test_Recall": round(recall_score(y_test, pred), 4),
                "Test_F1": round(f1_score(y_test, pred), 4),
                "Test_ROC_AUC": round(roc_auc_score(y_test, proba), 4),
            }
        )
        cau_hinh.append({"Mo_Hinh": ten, "Sieu_tham_so_tot_nhat": str(gs.best_params_)})
        print(f"{ten:22s} | {gs.best_params_} | recall CV={gs.best_score_:.3f} | test F1={f1_score(y_test, pred):.3f}")

    bang = pd.DataFrame(ket_qua).sort_values("Test_F1", ascending=False)
    bang.to_csv(OUT_TAB / "02_bang_so_sanh_mo_hinh.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cau_hinh).to_csv(OUT_TAB / "02_sieu_tham_so.csv", index=False, encoding="utf-8-sig")
    print("\n", bang.to_string(index=False))

    # --- Biểu đồ đánh giá ---
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (ten, m) in zip(axes, da_huan_luyen.items()):
        cm = confusion_matrix(y_test, m.predict(X_test))
        ConfusionMatrixDisplay(cm, display_labels=["Lành", "Ác"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(ten, fontsize=10)
    fig.suptitle("Confusion Matrix trên tập Test")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_confusion_matrix.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for ten, m in da_huan_luyen.items():
        RocCurveDisplay.from_estimator(m, X_test, y_test, ax=ax, name=ten)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title("Đường ROC trên tập Test")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_roc_curve.png")
    plt.close(fig)

    # Độ quan trọng đặc trưng (Random Forest)
    rf = da_huan_luyen["Random Forest"].named_steps["clf"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp.index, imp.values, color="#10b981")
    ax.set_title("Top 10 đặc trưng quan trọng (Random Forest)")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_feature_importance_rf.png")
    plt.close(fig)
    imp.sort_values(ascending=False).round(4).to_csv(OUT_TAB / "02_feature_importance_rf.csv", header=["importance"], encoding="utf-8-sig")

    # --- Lưu mô hình + thông tin phục vụ app ---
    for ten, m in da_huan_luyen.items():
        joblib.dump(m, OUT_MOD / (ten.split(" (")[0].replace(" ", "_").lower() + ".joblib"))
    meta = {
        "feature_names": list(X.columns),
        "feature_mean": X_train.mean().to_dict(),
        "feature_min": X.min().to_dict(),
        "feature_max": X.max().to_dict(),
        "top_features": list(imp.sort_values(ascending=False).index[:8]),
    }
    joblib.dump(meta, OUT_MOD / "meta.joblib")
    print("\nDa luu mo hinh, bang, bieu do vao thu muc outputs/")


if __name__ == "__main__":
    main()
