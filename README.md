# Ứng dụng sàng lọc khối u vú bằng Machine Learning

- **Môn học:** Học máy – Trường Đại học Thủy Lợi
- **Sinh viên thực hiện:** Đỗ Hải Anh (MSSV: 2451260969)

## 1. Bài toán

Dự đoán một khối u vú là **lành tính** hay **ác tính** từ 30 số đo của tế bào (bán kính, kết cấu, diện tích, độ lõm...).
Đây là bài toán **phân loại nhị phân**. Lớp cần phát hiện là *ác tính*, nên chỉ số được ưu tiên là **Recall** (không bỏ sót ca ác tính).

- Dữ liệu: Wisconsin Breast Cancer (569 mẫu, 30 đặc trưng, không thiếu dữ liệu, 37,3% ác tính). Có sẵn trong scikit-learn nên không cần tải.
- 4 mô hình: Logistic Regression, Decision Tree (CART), Random Forest, SVM (RBF).

## 2. Cấu trúc thư mục

```text
DoAn_HaiAnh/
├── app.py                 # Ứng dụng web (Streamlit)
├── src/train.py           # EDA + huấn luyện + đánh giá + lưu mô hình
├── data/breast_cancer.csv # Dữ liệu (sinh ra khi chạy train.py)
├── outputs/
│   ├── models/            # Mô hình đã huấn luyện (.joblib)
│   ├── tables/            # Bảng kết quả (.csv)
│   └── figures/           # Biểu đồ (.png)
└── requirements.txt
```

## 3. Cách chạy

```bash
pip install -r requirements.txt
python src/train.py        # huấn luyện (khoảng 1 phút), sinh outputs/
streamlit run app.py       # mở ứng dụng tại http://localhost:8501
```

## 4. Quy trình kỹ thuật

1. **EDA:** phân bố nhãn, tương quan, boxplot theo nhóm.
2. **Chia dữ liệu:** 80% Train / 20% Test, có `stratify` để giữ tỉ lệ ác tính.
3. **Chống rò rỉ dữ liệu:** `StandardScaler` nằm trong `Pipeline`, chỉ fit trên Train.
4. **Chọn siêu tham số:** `GridSearchCV` 5-fold, tối ưu theo Recall.
5. **Đánh giá trên Test:** Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix.

## 5. Kết quả (tập Test, 114 mẫu)

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM (RBF) | 0,974 | 1,000 | 0,929 | 0,963 | 0,993 |
| Logistic Regression | 0,965 | 0,975 | 0,929 | 0,951 | 0,996 |
| Random Forest | 0,965 | 1,000 | 0,905 | 0,950 | 0,995 |
| Decision Tree (CART) | 0,930 | 0,947 | 0,857 | 0,900 | 0,925 |

SVM cho F1 cao nhất. Logistic Regression có AUC cao nhất và đơn giản, dễ giải thích. Cây quyết định đơn lẻ kém hơn vì phương sai cao, Random Forest khắc phục được điều này.
Kết quả có thể chênh nhẹ nếu đổi `random_state` hoặc cách chia dữ liệu, vì tập Test chỉ có 114 mẫu.

## 6. Hạn chế và hướng phát triển

- Tập Test nhỏ nên các chỉ số dao động; có thể dùng cross-validation để đánh giá ổn định hơn.
- Chưa hiệu chỉnh ngưỡng quyết định (mặc định 0,5); có thể hạ ngưỡng để tăng Recall.
- Dữ liệu một nguồn, chưa kiểm chứng trên bệnh viện khác.
