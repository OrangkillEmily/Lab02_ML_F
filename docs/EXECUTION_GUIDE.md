
# EXECUTION GUIDE — Hướng dẫn thực thi Lab02

## 1. Introduction — Giới thiệu

Tài liệu này hướng dẫn cách cài đặt môi trường, thực thi Pipeline, huấn luyện mô hình, đánh giá kết quả và sử dụng các chức năng dự đoán trong dự án Lab02 - Retail Spending Prediction.

Dự án sử dụng Python để triển khai quy trình Machine Learning, bao gồm:

1. Exploratory Data Analysis (EDA).
2. Data Preprocessing.
3. Model Training.
4. Model Evaluation.
5. Report Generation.
6. Inference và ứng dụng Streamlit.

## 2. Project Requirements — Yêu cầu hệ thống

### Software Requirements

| Software | Purpose |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| VS Code | Môi trường phát triển |
| Jupyter Notebook | Phân tích và trực quan hóa dữ liệu |
| PowerShell / Terminal | Thực thi các lệnh |
| Git | Quản lý mã nguồn (nếu sử dụng) |

### Python Libraries

Các thư viện được khai báo trong `requirements.txt`:

| Library | Purpose |
|---|---|
| NumPy | Tính toán ma trận và dữ liệu số |
| Pandas | Xử lý dữ liệu |
| Matplotlib | Trực quan hóa dữ liệu |
| Seaborn | Biểu đồ thống kê |
| Streamlit | Xây dựng giao diện ứng dụng |
| PyYAML | Đọc cấu hình YAML |
| Scikit-learn | Các công cụ hỗ trợ Machine Learning |
| XGBoost | Thư viện XGBoost |
| Jupyter | Chạy Notebook |
| Joblib | Hỗ trợ thực thi song song |

## 3. Environment Setup — Cài đặt môi trường

### Step 1 — Open Project

Mở thư mục gốc `Lab02_ML_Fi` bằng VS Code.

Đảm bảo Terminal đang đứng tại thư mục chứa `config.yaml` và `requirements.txt`.

### Step 2 — Create Virtual Environment

Tạo môi trường ảo:

```powershell
python -m venv .venv
```

### Step 3 — Activate Virtual Environment

Kích hoạt môi trường ảo trên Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Nếu sử dụng Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### Step 4 — Install Dependencies

Cài đặt các thư viện cần thiết:

```powershell
pip install -r requirements.txt
```

Kiểm tra Python:

```powershell
python --version
```

## 4. Configuration — Cấu hình dự án

Các cấu hình chính được lưu trong file `config.yaml`.

### 4.1 Project Paths

```yaml
paths:
  raw_data: "data/raw/customer_shopping_behavior.csv"
  processed_data: "data/processed"
  models_dir: "models"
  log_file: "reports/experiment_logs.csv"
  metrics_file: "reports/metrics_summary.csv"
  logs_dir: "logs"
  progress_dir: "progress_results"
  reports_dir: "reports"
```

Các đường dẫn xác định vị trí dữ liệu, mô hình, log và báo cáo.

### 4.2 Preprocessing Configuration

```yaml
preprocessing:
  test_size: 0.2
  random_state: 42
```

- `test_size = 0.2`: sử dụng 20% dữ liệu cho tập kiểm tra.
- `random_state = 42`: cố định trạng thái ngẫu nhiên để hỗ trợ tái lập kết quả.

### 4.3 Model Hyperparameters

Các tham số của bốn mô hình được cấu hình trong mục `hyperparameters` của `config.yaml`.

Có thể điều chỉnh các tham số trước khi thực hiện huấn luyện.

## 5. Run Complete Pipeline — Chạy toàn bộ Pipeline

Đây là phương pháp được khuyến nghị để thực hiện toàn bộ quy trình Lab02.

Tại thư mục gốc dự án, chạy:

```powershell
python -m src.pipeline
```

### Pipeline Workflow

```text
       Start Pipeline
             |
             v
       Create Run_ID
             |
             v
             EDA
             |
             v
       Preprocessing
             |
             v
       Training Models
             |
             v
        Evaluation
             |
             v
      Generate Report
             |
             v
       Save Tracking
             |
             v
          Finish
```

### Pipeline Execution Steps

**Step 1 — EDA**

- Đọc dữ liệu gốc.
- Thực hiện phân tích dữ liệu.
- Kiểm tra ngoại lệ.
- Tạo các biểu đồ khám phá dữ liệu.

**Step 2 — Preprocessing**

- Làm sạch dữ liệu.
- Xử lý các biến đầu vào.
- Tạo đặc trưng.
- Mã hóa các biến phân loại.
- Chia dữ liệu thành Train và Test.
- Lưu dữ liệu đã xử lý.

**Step 3 — Training**

Huấn luyện bốn mô hình:

- Linear Regression.
- Decision Tree Regression.
- Random Forest Regression.
- XGBoost Regression.

Các mô hình sau khi huấn luyện được lưu dưới dạng `.pkl` trong thư mục `models/`.

**Step 4 — Evaluation**

- Đánh giá mô hình trên tập Train và Test.
- Tính MAE, MSE, RMSE và R².
- Tạo biểu đồ đánh giá.
- Lưu kết quả vào `reports/metrics_summary.csv`.

**Step 5 — Reporting**

Tạo báo cáo tổng hợp theo Run_ID.

Các thông tin về trạng thái Pipeline, thời gian thực hiện và kết quả từng giai đoạn được lưu lại.

## 6. Run Individual Modules — Chạy từng giai đoạn riêng

Ngoài chạy toàn bộ Pipeline, có thể thực hiện từng module riêng biệt.

Lưu ý: Khi chạy thủ công, cần đảm bảo các giai đoạn trước đã hoàn thành và dữ liệu đầu vào đã tồn tại.

### 6.1 Exploratory Data Analysis

```powershell
python -m src.eda
```

Thực hiện phân tích và khám phá dữ liệu.

### 6.2 Data Preprocessing

```powershell
python -m src.preprocess
```

Tiền xử lý dữ liệu và tạo các tập Train/Test.

### 6.3 Model Training

```powershell
python -m src.train
```

Huấn luyện bốn mô hình và lưu các file `.pkl`.

### 6.4 Model Evaluation

```powershell
python -m src.evaluate
```

Đánh giá hiệu suất các mô hình và lưu kết quả.

**Lưu ý:** Chạy riêng từng module không tự động thực hiện toàn bộ các bước trực quan hóa, tracking và reporting như `src.pipeline`.

## 7. Prediction — Dự đoán dữ liệu mới

Lab02 hỗ trợ dự đoán thông qua giao diện dòng lệnh (CLI).

### 7.1 CLI Prediction

Trước khi dự đoán, cần đảm bảo đã chạy Pipeline để tạo:

- `data/processed/mappings.pkl`
- Các file mô hình trong `models/`

Ví dụ sử dụng XGBoost:

```powershell
python -m src.predict --date 2026-11-15 --location Mumbai --age 30 --gender Female --category Clothing --brand Puma --model xgboost.pkl
```

### 7.2 Available Arguments

| Argument | Description | Example |
|---|---|---|
| `--date` | Ngày giao dịch | `2026-11-15` |
| `--location` | Khu vực khách hàng | `Mumbai` |
| `--age` | Tuổi khách hàng | `30` |
| `--gender` | Giới tính | `Female` |
| `--category` | Danh mục sản phẩm | `Clothing` |
| `--brand` | Thương hiệu | `Puma` |
| `--model` | File mô hình sử dụng | `xgboost.pkl` |

Các giá trị phân loại cần phù hợp với dữ liệu và mappings đã tạo trong quá trình tiền xử lý.

Kết quả dự đoán được hiển thị trực tiếp trên Terminal.

## 8. Streamlit Application — Chạy ứng dụng

Lab02 tích hợp giao diện Streamlit với ba chức năng chính:

1. Dự báo chi tiêu khách hàng (Regression).
2. Dự báo tổng chi tiêu trong 7 ngày tiếp theo (Time Series).
3. Gợi ý sản phẩm (Recommender System).

Chạy ứng dụng bằng lệnh:

```powershell
python -m streamlit run app.py
```

Sau khi khởi động, Streamlit hiển thị địa chỉ truy cập ứng dụng trên trình duyệt.

Ứng dụng sử dụng các mô hình đã huấn luyện và dữ liệu cần thiết trong thư mục dự án.

## 9. Experiment Tracking — Theo dõi thực nghiệm

Mỗi lần chạy toàn bộ Pipeline sẽ tạo một Run_ID riêng để theo dõi quá trình thực hiện.

Các kết quả được lưu tại:

| Location | Description |
|---|---|
| `logs/pipeline_<Run_ID>.log` | Log chi tiết của Pipeline |
| `progress_results/progress_<Run_ID>.json` | Trạng thái và thời gian từng giai đoạn |
| `reports/experiment_logs.csv` | Lịch sử cấu hình và thời gian huấn luyện |
| `reports/metrics_summary.csv` | Các chỉ số đánh giá mô hình |
| `reports/figures/<Run_ID>/` | Biểu đồ của từng lần chạy |
| `reports/report_<Run_ID>.md` | Báo cáo Markdown |
| `reports/report_<Run_ID>.html` | Báo cáo HTML |

Không xóa hoặc ghi đè kết quả của các lần chạy trước nếu cần lưu lịch sử thực nghiệm.

## 10. Troubleshooting — Xử lý lỗi thường gặp

### Error 1 — ModuleNotFoundError

Nguyên nhân: Chưa cài đặt đầy đủ thư viện.

Cách xử lý:

```powershell
pip install -r requirements.txt
```

### Error 2 — FileNotFoundError

Nguyên nhân: Không tìm thấy dữ liệu hoặc file cần thiết.

Cách xử lý:

- Kiểm tra thư mục `data/raw/`.
- Kiểm tra đường dẫn trong `config.yaml`.
- Đảm bảo Terminal đang đứng tại thư mục gốc dự án.

### Error 3 — Missing Model or Mappings

Nguyên nhân: Chưa thực hiện Pipeline hoặc chưa tạo các file mô hình và mappings.

Cách xử lý:

```powershell
python -m src.pipeline
```

### Error 4 — Streamlit Cannot Load Model

Nguyên nhân: File mô hình chưa tồn tại trong thư mục `models/`.

Cách xử lý:

Chạy Pipeline để thực hiện tiền xử lý và huấn luyện mô hình trước khi khởi động ứng dụng.

## 11. Expected Outputs — Kết quả đầu ra

Sau khi thực hiện thành công Pipeline, các thư mục kết quả chính bao gồm:

```text
Lab02_ML_Fi/
├── data/
│   └── processed/
│       ├── X_train.pkl
│       ├── X_test.pkl
│       ├── y_train.pkl
│       ├── y_test.pkl
│       └── mappings.pkl
├── models/
│   ├── linear_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── xgboost.pkl
├── logs/
│   └── pipeline_<Run_ID>.log
├── progress_results/
│   └── progress_<Run_ID>.json
└── reports/
    ├── figures/
    ├── metrics_summary.csv
    ├── experiment_logs.csv
    ├── report_<Run_ID>.md
    └── report_<Run_ID>.html
```

Kết quả thực tế có thể bổ sung các file và thư mục khác tùy theo quá trình thực thi.

## 12. Conclusion — Kết luận

Tài liệu cung cấp quy trình cài đặt, cấu hình và thực thi dự án Lab02.

Người dùng có thể chạy toàn bộ Pipeline để tự động thực hiện các giai đoạn EDA, Preprocessing, Training, Evaluation và Reporting; hoặc chạy từng module riêng biệt khi cần kiểm tra và phát triển từng thành phần.

Ngoài ra, dự án hỗ trợ dự đoán dữ liệu mới thông qua CLI và cung cấp giao diện tương tác bằng Streamlit.
