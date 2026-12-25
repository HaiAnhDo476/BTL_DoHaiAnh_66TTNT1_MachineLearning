"""
Ứng dụng web hỗ trợ sàng lọc khối u vú (lành tính / ác tính) bằng Machine Learning.
Chạy:  streamlit run app.py
Lưu ý: sản phẩm phục vụ học tập, KHÔNG thay thế chẩn đoán y khoa.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "outputs" / "models"
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"

TEN_MO_HINH = {
    "SVM (RBF)": "svm.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Decision Tree (CART)": "decision_tree.joblib",
}

st.set_page_config(page_title="Sàng lọc khối u vú bằng ML", page_icon="🩺", layout="wide")


@st.cache_resource
def nap_mo_hinh(file_name):
    return joblib.load(MODELS / file_name)


@st.cache_resource
def nap_meta():
    return joblib.load(MODELS / "meta.joblib")


if not (MODELS / "meta.joblib").exists():
    st.error("Chưa có mô hình. Hãy chạy `python src/train.py` trước.")
    st.stop()

meta = nap_meta()
st.title("🩺 Sàng lọc khối u vú bằng Machine Learning")
st.caption("Đồ án môn Học máy – Đỗ Hải Anh – Trường Đại học Thủy Lợi. Chỉ phục vụ học tập, không thay thế chẩn đoán của bác sĩ.")

tab_dd, tab_ss, tab_dl = st.tabs(["🔮 Dự đoán", "📊 So sánh mô hình", "🗂️ Dữ liệu & biểu đồ"])

# ---------------------------------------------------------------- Dự đoán
with tab_dd:
    ten = st.selectbox("Chọn mô hình", list(TEN_MO_HINH), index=0)
    model = nap_mo_hinh(TEN_MO_HINH[ten])

    st.markdown("Nhập các chỉ số quan trọng nhất (các đặc trưng còn lại lấy giá trị trung bình của tập huấn luyện).")
    gia_tri = dict(meta["feature_mean"])
    cols = st.columns(2)
    for i, f in enumerate(meta["top_features"]):
        lo, hi, mean = meta["feature_min"][f], meta["feature_max"][f], meta["feature_mean"][f]
        with cols[i % 2]:
            gia_tri[f] = st.slider(f, float(lo), float(hi), float(mean), step=float((hi - lo) / 200))

    if st.button("Dự đoán", type="primary"):
        x = pd.DataFrame([gia_tri])[meta["feature_names"]]
        p_ac = float(model.predict_proba(x)[0, 1])
        if p_ac >= 0.5:
            st.error(f"Kết quả: **ÁC TÍNH** – xác suất {p_ac:.1%}")
        else:
            st.success(f"Kết quả: **LÀNH TÍNH** – xác suất ác tính chỉ {p_ac:.1%}")
        st.progress(p_ac, text=f"Xác suất ác tính: {p_ac:.1%}")
        st.info("Đây chỉ là kết quả tham khảo từ mô hình. Cần xét nghiệm và bác sĩ chuyên khoa để kết luận.")

    with st.expander("Hoặc thử nhanh với mẫu thật trong dữ liệu"):
        df = pd.read_csv(ROOT / "data" / "breast_cancer.csv")
        idx = st.number_input("Chọn số thứ tự mẫu", 0, len(df) - 1, 0)
        mau = df.iloc[[int(idx)]]
        p = float(model.predict_proba(mau[meta["feature_names"]])[0, 1])
        thuc_te = "Ác tính" if int(mau["ac_tinh"].iloc[0]) == 1 else "Lành tính"
        st.write(f"Thực tế: **{thuc_te}** | Mô hình dự đoán xác suất ác tính: **{p:.1%}**")

# ---------------------------------------------------------------- So sánh
with tab_ss:
    st.subheader("Kết quả 4 mô hình trên tập Test")
    st.dataframe(pd.read_csv(TABLES / "02_bang_so_sanh_mo_hinh.csv"), hide_index=True)
    st.caption("Recall = tỉ lệ ca ác tính được phát hiện. Với bài toán y tế, bỏ sót ca ác tính nghiêm trọng hơn báo nhầm, nên Recall được ưu tiên.")
    c1, c2 = st.columns(2)
    c1.image(str(FIGS / "03_roc_curve.png"), caption="Đường ROC")
    c2.image(str(FIGS / "03_feature_importance_rf.png"), caption="Đặc trưng quan trọng (Random Forest)")
    st.image(str(FIGS / "03_confusion_matrix.png"), caption="Confusion Matrix")

# ---------------------------------------------------------------- Dữ liệu
with tab_dl:
    st.subheader("Dữ liệu Wisconsin Breast Cancer")
    st.write("569 mẫu, 30 đặc trưng số đo từ ảnh tế bào chọc hút (FNA); nhãn: lành tính / ác tính.")
    st.dataframe(pd.read_csv(ROOT / "data" / "breast_cancer.csv").head(50))
    a, b = st.columns(2)
    a.image(str(FIGS / "01_phan_bo_nhan.png"))
    b.image(str(FIGS / "01_boxplot_dac_trung.png"))
    st.image(str(FIGS / "01_ma_tran_tuong_quan.png"))
