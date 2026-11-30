# LAB02 - DỰ ĐOÁN CHI TIÊU MUA SẮM

Dự án phân tích hành vi mua sắm của khách hàng và xây dựng hệ thống dự đoán chi tiêu bằng các thuật toán Machine Learning.

## 1. Mục tiêu dự án

- Khám phá và phân tích dữ liệu mua sắm khách hàng (EDA).
- Tiền xử lý dữ liệu, tạo đặc trưng và mã hóa các biến phân loại.
- Huấn luyện và so sánh 4 mô hình hồi quy:
  - Linear Regression
  - Decision Tree Regression
  - Random Forest Regression
  - XGBoost (tự cài đặt)
- Đánh giá hiệu suất mô hình bằng các chỉ số MAE, MSE, RMSE và R2.
- Dự đoán chi tiêu cho giao dịch mới.
- Xây dựng ứng dụng Streamlit hỗ trợ dự đoán chi tiêu, dự báo chuỗi thời gian và gợi ý sản phẩm.

## 2. Cấu trúc dự án

```text
Lab02_ML_Fi/
├── agents/
│   ├── description.md
│   ├── LAB.md
│   ├── RULE.md
│   └── stepbystep.md
│
├── config.yaml
├── app.py
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── customer_shopping_behavior.csv
│   └── processed/
│       ├── X_train.pkl
│       ├── X_test.pkl
│       ├── y_train.pkl
│       ├── y_test.pkl
│       └── mappings.pkl
│
├── docs/
│   ├── images/
│   ├── Lab02_descript.md
│   ├── Training_Phase.md
│   ├── Evaluation_Phase.md
│   ├── Inference_Phase.md
│   └── experiment_logs.csv
│
├── logs/
├── models/
│   ├── linear_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── xgboost.pkl
│
├── notebooks/
│   └── Lab02_Report.ipynb
│
├── progress_results/
│
├── reports/
│   ├── figures/
│   │   └── <Run_ID>/
│   ├── experiment_logs.csv
│   ├── metrics_summary.csv
│   ├── report_<Run_ID>.md
│   ├── report_<Run_ID>.html
│   └── report_<Run_ID>.pdf
│
└── src/
    ├── models/
    │   ├── arima.py
    │   ├── decision_tree.py
    │   ├── linear_regression.py
    │   ├── random_forest.py
    │   ├── recommender.py
    │   └── xgboost.py
    │
    ├── __init__.py
    ├── eda.py
    ├── evaluate.py
    ├── pipeline.py
    ├── predict.py
    ├── preprocess.py
    ├── report.py
    ├── tracking.py
    ├── train.py
    ├── utils.py
    └── visualize.py
```

## 3. Cài đặt môi trường

Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo trên Windows:

```bash
.venv\Scripts\activate
```

Cài đặt các thư viện cần thiết:

```bash
pip install -r requirements.txt
```

Nếu cần xuất báo cáo PDF, cài đặt thêm ReportLab:

```bash
pip install reportlab
```

## 4. Chạy Pipeline

Thực hiện lệnh sau tại thư mục gốc của dự án:

```bash
python -m src.pipeline
```

Pipeline thực hiện lần lượt các giai đoạn:

1. **EDA:** Đọc và khám phá dữ liệu, phân tích ngoại lệ và tạo biểu đồ trực quan.
2. **Preprocessing:** Làm sạch dữ liệu, tạo đặc trưng, mã hóa biến phân loại và chia dữ liệu thành tập Train và Test.
3. **Training:** Huấn luyện 4 mô hình hồi quy theo các siêu tham số trong `config.yaml` và lưu mô hình đã huấn luyện.
4. **Evaluation:** Đánh giá các mô hình trên tập Train và Test bằng MAE, MSE, RMSE và R2.
5. **Reporting:** Tổng hợp kết quả, tạo báo cáo và lưu thông tin lần chạy thông qua Run_ID.

## 5. Dự đoán chi tiêu

Sau khi Pipeline chạy thành công, sử dụng lệnh sau để dự đoán chi tiêu cho một giao dịch mới:

```bash
python -m src.predict --date 2026-11-15 --location Mumbai --age 30 --gender Female --category Clothing --brand Puma --model xgboost.pkl
```

Ý nghĩa các tham số:

| Tham số | Ý nghĩa |
|---|---|
| `--date` | Ngày thực hiện giao dịch |
| `--location` | Địa điểm của khách hàng |
| `--age` | Độ tuổi khách hàng |
| `--gender` | Giới tính khách hàng |
| `--category` | Danh mục sản phẩm |
| `--brand` | Thương hiệu sản phẩm |
| `--model` | File mô hình được sử dụng để dự đoán |

Module dự đoán sử dụng mô hình đã lưu và file `mappings.pkl` để chuẩn bị dữ liệu đầu vào, sau đó đưa dữ liệu vào mô hình để dự đoán số tiền chi tiêu.

## 6. Chạy ứng dụng Streamlit

Khởi chạy ứng dụng bằng lệnh:

```bash
streamlit run app.py
```

Ứng dụng cung cấp 3 chức năng chính:

- **Dự đoán chi tiêu:** Dự đoán số tiền khách hàng có thể chi tiêu bằng mô hình hồi quy được lựa chọn.
- **Dự báo chuỗi thời gian:** Dự báo tổng chi tiêu trong 7 ngày tiếp theo bằng phương pháp tự hồi quy.
- **Gợi ý sản phẩm:** Đề xuất sản phẩm dựa trên đánh giá của khách hàng và phương pháp lọc cộng tác.

## 7. Theo dõi tiến trình và quản lý kết quả

Mỗi lần chạy Pipeline được cấp một mã định danh duy nhất gọi là `Run_ID`.

Thông tin tiến trình và kết quả được lưu tại các thư mục, file sau:

| Thư mục / File | Chức năng |
|---|---|
| `logs/` | Lưu nhật ký hoạt động của Pipeline |
| `progress_results/` | Lưu file JSON theo dõi trạng thái từng lần chạy |
| `models/` | Lưu các mô hình đã huấn luyện |
| `data/processed/` | Lưu dữ liệu đã tiền xử lý và các bảng ánh xạ |
| `reports/experiment_logs.csv` | Lưu lịch sử các lần thực nghiệm huấn luyện |
| `reports/metrics_summary.csv` | Lưu kết quả đánh giá các mô hình theo Run_ID |
| `reports/figures/<Run_ID>/` | Lưu biểu đồ được tạo trong từng lần chạy |
| `reports/report_<Run_ID>.md` | Báo cáo định dạng Markdown |
| `reports/report_<Run_ID>.html` | Báo cáo định dạng HTML |
| `reports/report_<Run_ID>.pdf` | Báo cáo định dạng PDF nếu môi trường hỗ trợ ReportLab |

Run_ID giúp xác định và quản lý kết quả tương ứng với từng lần thực hiện Pipeline.

**Lưu ý:** Cần chạy Pipeline thành công trước khi sử dụng module dự đoán hoặc ứng dụng Streamlit để đảm bảo dữ liệu đã xử lý, bảng ánh xạ và các mô hình cần thiết đã được tạo.
