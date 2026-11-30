
# FILE GUIDE — Hướng dẫn cấu trúc và chức năng tệp tin Lab02

## 1. Introduction — Giới thiệu

Tài liệu này mô tả cấu trúc thư mục, chức năng và mối liên hệ giữa các tệp trong dự án Lab02 - Retail Spending Prediction.

Mục tiêu là giúp người đọc hiểu được:
- Mỗi tệp được sử dụng để làm gì (WHAT).
- Tại sao cần tệp đó (WHY).
- Tệp nằm ở đâu trong dự án (WHERE).
- Tệp liên quan đến những thành phần nào (WHICH).
- Khi nào tệp được sử dụng (WHEN).
- Tệp hoạt động như thế nào (HOW).

## 2. Project Structure — Cấu trúc dự án

```text
Lab02_ML_Fi/
│
├── agents/
│   ├── description.md
│   ├── LAB.md
│   ├── RULE.md
│   └── stepbystep.md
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
│   ├── Evaluation_Phase.md
│   ├── Inference_Phase.md
│   ├── Lab02_descript.md
│   ├── Training_Phase.md
│   ├── LinearRegression.md
│   ├── DecisionTreeRegression.md
│   ├── RandomForestRegression.md
│   ├── XGBoostRegression.md
│   ├── Model_Comparison.md
│   ├── EXECUTION_GUIDE.md
│   ├── FILE_GUIDE.md
│   ├── experiment_logs.csv
│   └── images/
│
├── logs/
│   └── pipeline_<Run_ID>.log
│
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
│   └── progress_<Run_ID>.json
│
├── reports/
│   ├── figures/
│   ├── experiment_logs.csv
│   ├── metrics_summary.csv
│   ├── report_<Run_ID>.md
│   ├── report_<Run_ID>.html
│   └── report_<Run_ID>.pdf
│
├── src/
│   ├── models/
│   │   ├── arima.py
│   │   ├── decision_tree.py
│   │   ├── linear_regression.py
│   │   ├── random_forest.py
│   │   ├── recommender.py
│   │   └── xgboost.py
│   │
│   ├── eda.py
│   ├── evaluate.py
│   ├── pipeline.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── report.py
│   ├── tracking.py
│   ├── train.py
│   ├── utils.py
│   ├── visualize.py
│   └── __init__.py
│
├── app.py
├── config.yaml
├── README.md
└── requirements.txt
```

*Lưu ý: Đây là cấu trúc tổng hợp gồm các tệp nguồn và những artifact được tạo trong quá trình thực nghiệm. Các thư mục kết quả có thể thay đổi theo từng Run_ID.*

---

# PART I — ROOT FILES

## 3. config.yaml

### WHAT — File này là gì?

File cấu hình trung tâm của dự án, lưu trữ các tham số tiền xử lý, hyperparameters và đường dẫn thư mục.

### WHY — Tại sao cần file này?

Giúp tách biệt cấu hình khỏi mã nguồn Python. Khi cần thay đổi tham số huấn luyện hoặc đường dẫn, người dùng chỉ cần chỉnh sửa tại một nơi.

### WHERE — File nằm ở đâu?

`Lab02_ML_Fi/config.yaml`

### WHICH — Sử dụng bởi những thành phần nào?

- `src/train.py`
- `src/pipeline.py`
- Các module cần đọc cấu hình mô hình.

### HOW — File hoạt động như thế nào?

File được tổ chức thành ba nhóm chính:

**1. paths**

Khai báo các đường dẫn:

- `raw_data`: dữ liệu gốc.
- `processed_data`: dữ liệu sau tiền xử lý.
- `models_dir`: thư mục lưu mô hình.
- `log_file`: lịch sử thực nghiệm.
- `metrics_file`: kết quả đánh giá.
- `logs_dir`: thư mục log.
- `progress_dir`: thư mục tracking.
- `reports_dir`: thư mục báo cáo.

**2. preprocessing**

Cấu hình chia dữ liệu:

- `test_size = 0.2`
- `random_state = 42`

**3. hyperparameters**

Chứa tham số của bốn mô hình:

- Linear Regression.
- Decision Tree.
- Random Forest.
- XGBoost.

---

## 4. requirements.txt

### WHAT

Danh sách các thư viện Python cần thiết để chạy dự án.

### WHY

Giúp thiết lập môi trường nhất quán trên các máy tính khác nhau.

### WHERE

`Lab02_ML_Fi/requirements.txt`

### WHICH

Các thư viện chính:

| Library | Purpose |
|---|---|
| NumPy | Tính toán số học và ma trận |
| Pandas | Xử lý dữ liệu |
| Matplotlib | Trực quan hóa |
| Seaborn | Biểu đồ thống kê |
| Streamlit | Giao diện ứng dụng |
| PyYAML | Đọc file YAML |
| Scikit-learn | Công cụ hỗ trợ Machine Learning |
| XGBoost | Thư viện XGBoost |
| Jupyter | Chạy Notebook |

### HOW

Cài đặt toàn bộ thư viện bằng lệnh:

```bash
pip install -r requirements.txt
```

---

## 5. README.md

### WHAT

Tệp giới thiệu tổng quan về dự án.

### WHY

Cung cấp thông tin ban đầu cho người sử dụng, bao gồm mục tiêu, cách cài đặt và hướng dẫn thực thi.

### WHERE

`Lab02_ML_Fi/README.md`

### HOW

README đóng vai trò là tài liệu giới thiệu chính tại thư mục gốc và hướng người đọc đến các tài liệu chi tiết trong `docs/`.

---

## 6. app.py

### WHAT

Tệp triển khai giao diện ứng dụng bằng Streamlit.

### WHY

Cho phép người dùng tương tác với các chức năng dự đoán và gợi ý sản phẩm thông qua giao diện trực quan.

### WHERE

`Lab02_ML_Fi/app.py`

### WHICH

Sử dụng:

- `src.predict.prepare_features`
- `src.models.arima.forecast_next_7_days`
- `src.models.recommender.get_recommendations`

### HOW

Ứng dụng được chia thành ba Tab:

**Tab 1 — Expenditure Prediction**

- Nhập thông tin giao dịch và khách hàng.
- Chọn mô hình hồi quy.
- Chuẩn bị đặc trưng đầu vào.
- Thực hiện dự đoán chi tiêu.

**Tab 2 — Time Series Forecasting**

- Sử dụng dữ liệu chi tiêu theo thời gian.
- Dự báo tổng chi tiêu trong 7 ngày tiếp theo.
- Hiển thị biểu đồ và bảng kết quả.

**Tab 3 — Product Recommendation**

- Nhập Customer ID.
- Phân tích thông tin đánh giá sản phẩm.
- Đưa ra danh sách sản phẩm gợi ý.

---

# PART II — SOURCE CODE (src/)

## 7. src/__init__.py

### WHAT

Tệp khởi tạo Python package `src`.

### WHY

Cho phép các module trong thư mục `src/` được import và thực thi theo dạng package.

### WHERE

`src/__init__.py`

### HOW

Được Python sử dụng khi import package hoặc module thuộc `src`.

## 8. src/eda.py

### WHAT

Module thực hiện Exploratory Data Analysis (EDA).

### WHY

Giúp tìm hiểu đặc điểm dữ liệu, phân tích phân phối, ngoại lệ và mối quan hệ giữa các biến trước khi huấn luyện.

### WHERE

`src/eda.py`

### WHICH

Các hàm chính:

- `load_data()`
- `basic_clean_for_eda()`
- `print_outlier_analysis()`
- `plot_outlier_boxplots()`
- `plot_correlation_heatmap()`
- `plot_top_selling_products()`
- `plot_timeseries_rolling_mean()`

### HOW

Đọc dữ liệu CSV, thực hiện phân tích cơ bản và tạo các biểu đồ phục vụ khám phá dữ liệu.

## 9. src/preprocess.py

### WHAT

Module tiền xử lý dữ liệu.

### WHY

Chuyển dữ liệu thô thành dữ liệu có thể sử dụng để huấn luyện mô hình.

### WHERE

`src/preprocess.py`

### WHICH

Các hàm chính:

- `clean_data()`
- `add_time_features()`
- `add_aggregate_features_and_encode()`
- `assert_no_leakage()`

### HOW

Quy trình chính:

1. Đọc dữ liệu gốc.
2. Làm sạch dữ liệu.
3. Tạo đặc trưng thời gian.
4. Tạo đặc trưng tổng hợp.
5. Mã hóa biến phân loại.
6. Kiểm tra rò rỉ dữ liệu.
7. Chia Train/Test.
8. Lưu dữ liệu và mappings.

## 10. src/train.py

### WHAT

Module huấn luyện các mô hình Machine Learning.

### WHY

Thực hiện quá trình học từ dữ liệu huấn luyện và tạo ra các mô hình phục vụ dự đoán.

### WHERE

`src/train.py`

### WHICH

Sử dụng:

- Các mô hình trong `src/models/`.
- Hyperparameters trong `config.yaml`.
- Dữ liệu trong `data/processed/`.

### HOW

Huấn luyện bốn mô hình:

1. Linear Regression.
2. Decision Tree Regression.
3. Random Forest Regression.
4. XGBoost Regression.

Sau khi huấn luyện, các mô hình được lưu dưới dạng `.pkl` trong thư mục `models/`.

## 11. src/evaluate.py

### WHAT

Module đánh giá hiệu suất các mô hình.

### WHY

Kiểm tra khả năng dự đoán của mô hình trên dữ liệu Train và Test.

### WHERE

`src/evaluate.py`

### WHICH

Các thành phần chính:

- `load_model()`
- `plot_diagnostic()`
- Các hàm tính toán trong `src/utils.py`.

### HOW

Thực hiện dự đoán trên tập dữ liệu, tính các chỉ số MAE, MSE, RMSE và R², sau đó lưu kết quả đánh giá và biểu đồ.

## 12. src/pipeline.py

### WHAT

Module điều phối toàn bộ quy trình thực nghiệm.

### WHY

Giúp thực hiện các giai đoạn của dự án theo một luồng thống nhất và theo dõi trạng thái từng giai đoạn.

### WHERE

`src/pipeline.py`

### WHICH

Các thành phần chính:

- EDA.
- Preprocessing.
- Training.
- Evaluation.
- Tracking.
- Reporting.
- Visualization.

### HOW

Pipeline tạo Run_ID, thực hiện lần lượt các giai đoạn, ghi nhận trạng thái và tổng hợp kết quả.

Đây là module được gọi bằng:

```bash
python -m src.pipeline
```

## 13. src/predict.py

### WHAT

Module thực hiện dự đoán dữ liệu mới thông qua CLI.

### WHY

Cho phép người dùng nhập thông tin giao dịch mới và nhận kết quả dự đoán mà không cần chạy lại toàn bộ quá trình huấn luyện.

### WHERE

`src/predict.py`

### WHICH

Các hàm chính:

- `load_pickle()`
- `prepare_features()`
- `main()`

### HOW

1. Nhận thông tin từ các tham số dòng lệnh.
2. Tải mappings đã lưu.
3. Tải mô hình được chọn.
4. Chuẩn bị đặc trưng đầu vào.
5. Thực hiện dự đoán.
6. Chuyển kết quả từ logarit về thang đo ban đầu bằng `np.expm1()`.
7. Hiển thị kết quả trên Terminal.

## 14. src/report.py

### WHAT

Module tạo báo cáo tổng hợp cho mỗi lần chạy Pipeline.

### WHY

Giúp lưu trữ kết quả thực nghiệm dưới dạng tài liệu có thể xem lại và chia sẻ.

### WHERE

`src/report.py`

### WHICH

Hàm chính:

- `generate_report(run_id, progress)`

### HOW

Sử dụng Run_ID và thông tin tiến trình để tạo các báo cáo:

- Markdown (`.md`).
- HTML (`.html`).
- PDF (`.pdf`).

Báo cáo được lưu trong thư mục `reports/`.

## 15. src/tracking.py

### WHAT

Module quản lý trạng thái và theo dõi các lần chạy Pipeline.

### WHY

Giúp phân biệt các lần thực nghiệm, lưu trạng thái và hỗ trợ kiểm tra quá trình thực hiện.

### WHERE

`src/tracking.py`

### WHICH

Các hàm chính:

- `create_run_id()`
- `initialize_progress()`
- `save_progress()`
- `update_run_status()`

### HOW

Mỗi lần chạy được tạo một Run_ID riêng.

Trạng thái thực nghiệm được lưu thành file JSON trong:

`progress_results/progress_<Run_ID>.json`

## 16. src/utils.py

### WHAT

Module chứa các hàm tiện ích dùng chung.

### WHY

Tránh lặp lại các phép chuyển đổi dữ liệu và tính toán trong nhiều module.

### WHERE

`src/utils.py`

### WHICH

Các hàm chính:

- `to_numpy_2d()`
- `to_numpy_1d()`
- `train_test_split_custom()`
- `calculate_mae()`
- `calculate_mse()`
- `calculate_rmse()`
- `calculate_r2()`

### HOW

Cung cấp các hàm xử lý dữ liệu dạng NumPy, chia tập dữ liệu và tính toán các chỉ số đánh giá.

## 17. src/visualize.py

### WHAT

Module tạo biểu đồ cho các giai đoạn của Pipeline.

### WHY

Giúp trực quan hóa dữ liệu, cấu hình huấn luyện và kết quả thực nghiệm.

### WHERE

`src/visualize.py`

### WHICH

Các hàm chính:

- `stage_dir()`
- `create_preprocessing_figures()`
- `create_training_figures()`

### HOW

Tạo và lưu các biểu đồ theo từng Run_ID và từng giai đoạn trong thư mục:

`reports/figures/<Run_ID>/`

---

# PART III — MACHINE LEARNING MODELS

## 18. src/models/

### WHAT

Thư mục chứa các thuật toán và mô hình được sử dụng trong dự án.

### WHY

Tách biệt phần triển khai thuật toán khỏi phần điều phối huấn luyện và đánh giá.

### WHERE

`src/models/`

### Các tệp chính

| File | Function |
|---|---|
| `linear_regression.py` | Hồi quy tuyến tính |
| `decision_tree.py` | Cây quyết định hồi quy |
| `random_forest.py` | Rừng ngẫu nhiên hồi quy |
| `xgboost.py` | Gradient Boosting hồi quy tự triển khai |
| `arima.py` | Dự báo chuỗi thời gian 7 ngày |
| `recommender.py` | Gợi ý sản phẩm |

### HOW

Bốn mô hình hồi quy được sử dụng trong quá trình huấn luyện và đánh giá.

Ngoài ra, `arima.py` và `recommender.py` hỗ trợ hai chức năng khác trong ứng dụng Streamlit.

### 18.1 linear_regression.py

Triển khai Linear Regression bằng phương pháp Normal Equation.

### 18.2 decision_tree.py

Triển khai Decision Tree Regression, xây dựng cây và tìm điểm phân chia dữ liệu.

### 18.3 random_forest.py

Kết hợp nhiều cây quyết định bằng Bootstrap Sampling và tổng hợp dự đoán.

### 18.4 xgboost.py

Triển khai Gradient Boosting theo hướng tuần tự, sử dụng các cây quyết định để cải thiện phần sai số dự đoán.

### 18.5 arima.py

Cung cấp hàm `forecast_next_7_days()` để dự báo tổng chi tiêu trong 7 ngày tiếp theo.

### 18.6 recommender.py

Cung cấp hàm `get_recommendations()` để gợi ý sản phẩm dựa trên dữ liệu đánh giá và độ tương đồng giữa người dùng.

---

# PART IV — DATA AND EXPERIMENT ARTIFACTS

## 19. data/

### WHAT

Thư mục lưu trữ dữ liệu đầu vào và dữ liệu đã xử lý.

### WHY

Tách biệt dữ liệu gốc với dữ liệu được sử dụng trong quá trình huấn luyện.

### WHERE

`data/`

### Structure

**data/raw/**

Chứa dữ liệu ban đầu:

`customer_shopping_behavior.csv`

**data/processed/**

Chứa dữ liệu đã qua tiền xử lý:

| File | Description |
|---|---|
| `X_train.pkl` | Đặc trưng huấn luyện |
| `X_test.pkl` | Đặc trưng kiểm tra |
| `y_train.pkl` | Nhãn huấn luyện |
| `y_test.pkl` | Nhãn kiểm tra |
| `mappings.pkl` | Các mapping mã hóa được sử dụng khi dự đoán |

## 20. models/

### WHAT

Thư mục lưu các mô hình sau khi huấn luyện.

### WHY

Cho phép tái sử dụng mô hình mà không cần huấn luyện lại mỗi lần dự đoán.

### WHERE

`models/`

### Files

- `linear_regression.pkl`
- `decision_tree.pkl`
- `random_forest.pkl`
- `xgboost.pkl`

### HOW

Các mô hình được lưu dưới dạng pickle và được tải lại trong `src/predict.py` hoặc `app.py`.

## 21. logs/

### WHAT

Thư mục lưu nhật ký thực thi Pipeline.

### WHY

Hỗ trợ kiểm tra quá trình chạy, thời gian và các thông báo lỗi.

### WHERE

`logs/`

### HOW

Mỗi lần chạy có thể tạo một file log gắn với Run_ID.

Ví dụ:

`pipeline_<Run_ID>.log`

## 22. progress_results/

### WHAT

Thư mục lưu trạng thái của từng lần chạy Pipeline.

### WHY

Giúp theo dõi tiến độ và trạng thái hoàn thành của từng giai đoạn.

### WHERE

`progress_results/`

### HOW

Mỗi lần chạy tạo một file JSON riêng:

`progress_<Run_ID>.json`

## 23. reports/

### WHAT

Thư mục lưu các kết quả và báo cáo thực nghiệm.

### WHY

Tập trung các kết quả đánh giá, biểu đồ và báo cáo được tạo tự động.

### Structure

**metrics_summary.csv**

Lưu các chỉ số đánh giá của các mô hình.

**experiment_logs.csv**

Lưu lịch sử thực nghiệm.

**figures/**

Lưu biểu đồ theo từng Run_ID và giai đoạn.

**report_<Run_ID>.md**

Báo cáo Markdown.

**report_<Run_ID>.html**

Báo cáo HTML.

**report_<Run_ID>.pdf**

Báo cáo PDF.

## 24. docs/

### WHAT

Thư mục chứa tài liệu mô tả và hướng dẫn dự án.

### WHY

Giúp người đọc hiểu thuật toán, quy trình, cấu trúc và kết quả thực nghiệm mà không cần đọc toàn bộ mã nguồn.

### Các tài liệu chính

| File | Description |
|---|---|
| `Lab02_descript.md` | Mô tả tổng quan dự án |
| `Training_Phase.md` | Giải thích giai đoạn huấn luyện |
| `Evaluation_Phase.md` | Giải thích giai đoạn đánh giá |
| `Inference_Phase.md` | Giải thích giai đoạn dự đoán |
| `LinearRegression.md` | Mô tả Linear Regression |
| `DecisionTreeRegression.md` | Mô tả Decision Tree |
| `RandomForestRegression.md` | Mô tả Random Forest |
| `XGBoostRegression.md` | Mô tả XGBoost |
| `Model_Comparison.md` | So sánh các mô hình |
| `EXECUTION_GUIDE.md` | Hướng dẫn cài đặt và chạy dự án |
| `FILE_GUIDE.md` | Hướng dẫn cấu trúc tệp tin |

**images/**

Lưu các hình ảnh minh họa phục vụ tài liệu.

**experiment_logs.csv**

Lưu bảng lịch sử thực nghiệm được đặt trong thư mục tài liệu.

## 25. notebooks/

### WHAT

Thư mục chứa Jupyter Notebook phục vụ phân tích và trình bày kết quả.

### WHERE

`notebooks/Lab02_Report.ipynb`

### HOW

Notebook được sử dụng để trình bày kết quả, biểu đồ và nội dung phân tích trong quá trình thực hiện Lab02.

## 26. agents/

### WHAT

Thư mục chứa các tài liệu mô tả nhiệm vụ, quy tắc và quy trình làm việc của dự án.

### Files

| File | Description |
|---|---|
| `description.md` | Mô tả nhiệm vụ |
| `LAB.md` | Nội dung và yêu cầu Lab |
| `RULE.md` | Các quy tắc thực hiện |
| `stepbystep.md` | Hướng dẫn các bước thực hiện |

---

# PART V — OVERALL WORKFLOW

## 27. Data Flow — Luồng hoạt động tổng thể

```text
        customer_shopping_behavior.csv
                    |
                    v
                 EDA
                    |
                    v
              Preprocessing
                    |
                    v
          Train / Test / Mappings
                    |
                    v
             Model Training
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Linear   Decision   Random
        Reg.      Tree      Forest
                    |
                    v
                 XGBoost
                    |
                    v
              Model Evaluation
                    |
                    v
           Metrics and Figures
                    |
                    v
             Report Generation
                    |
                    v
             Experiment Tracking
```

Ngoài luồng huấn luyện chính, ứng dụng Streamlit sử dụng các mô hình và module bổ trợ để cung cấp:

- Dự đoán chi tiêu khách hàng.
- Dự báo tổng chi tiêu trong 7 ngày.
- Gợi ý sản phẩm.

## 28. Conclusion — Kết luận

Cấu trúc Lab02 được tổ chức theo hướng tách biệt dữ liệu, thuật toán, quy trình thực thi và kết quả thực nghiệm.

Các thành phần chính có mối liên hệ như sau:

- `data/`: quản lý dữ liệu.
- `src/models/`: triển khai thuật toán.
- `src/`: thực hiện EDA, Preprocessing, Training, Evaluation, Prediction và Reporting.
- `config.yaml`: quản lý cấu hình.
- `models/`: lưu mô hình đã huấn luyện.
- `logs/` và `progress_results/`: theo dõi thực nghiệm.
- `reports/`: lưu kết quả và báo cáo.
- `docs/`: lưu tài liệu hướng dẫn và mô tả dự án.

Việc phân chia này giúp dự án dễ theo dõi, bảo trì, mở rộng và tái sử dụng.
