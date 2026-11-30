
# Model Comparison — So sánh các mô hình

## 1. Purpose — Mục đích

Tài liệu này trình bày kết quả thực nghiệm và so sánh hiệu suất của bốn thuật toán hồi quy được triển khai trong Lab02:

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression
4. XGBoost Regression

Mục tiêu là đánh giá khả năng dự đoán của từng mô hình, so sánh kết quả trên tập Train và Test, từ đó lựa chọn mô hình phù hợp nhất cho bài toán Retail Spending Prediction.

## 2. Experimental Setup — Thiết lập thực nghiệm

Các mô hình được huấn luyện và đánh giá trên cùng bộ dữ liệu sau khi tiền xử lý.

| Configuration | Value |
|---|---|
| Dataset | Customer Shopping Behavior |
| Task | Regression |
| Test Size | 0.2 |
| Random State | 42 |
| Training Set | 80% |
| Testing Set | 20% |
| Evaluation Metrics | MAE, MSE, RMSE, R² |

Các mô hình sử dụng chung dữ liệu huấn luyện và kiểm tra để đảm bảo tính công bằng khi so sánh.

## 3. Model Configuration — Cấu hình mô hình

Các hyperparameters được thiết lập trong `config.yaml`.

### 3.1 Linear Regression

| Parameter | Value |
|---|---|
| Algorithm | Normal Equation |
| Fit Intercept | True |

Linear Regression được sử dụng làm mô hình cơ sở (Baseline Model).

### 3.2 Decision Tree Regression

| Parameter | Value |
|---|---:|
| max_depth | 10 |
| min_samples_split | 20 |
| max_features | sqrt |

### 3.3 Random Forest Regression

| Parameter | Value |
|---|---:|
| n_trees | 100 |
| max_depth | 12 |
| min_samples_split | 20 |
| max_features | sqrt |

### 3.4 XGBoost Regression

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| learning_rate | 0.1 |
| max_depth | 5 |
| min_samples_split | 20 |
| subsample | 0.8 |
| max_features | sqrt |

## 4. Evaluation Metrics — Các chỉ số đánh giá

### Mean Absolute Error (MAE)

Đo sai số tuyệt đối trung bình giữa giá trị thực tế và giá trị dự đoán.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

MAE càng thấp thì dự đoán càng gần giá trị thực tế.

### Mean Squared Error (MSE)

Đo trung bình bình phương sai số dự đoán.

\[
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

MSE càng thấp càng tốt. Chỉ số này phạt nặng hơn đối với những sai số lớn.

### Root Mean Squared Error (RMSE)

Là căn bậc hai của MSE.

\[
RMSE=\sqrt{MSE}
\]

RMSE càng thấp thì mô hình càng có khả năng dự đoán chính xác.

### R-squared (R²)

Đánh giá mức độ mô hình giải thích sự biến thiên của biến mục tiêu.

\[
R^2=1-\frac{\sum(y_i-\hat{y}_i)^2}
{\sum(y_i-\bar{y})^2}
\]

R² càng gần 1 thì mô hình càng giải thích tốt dữ liệu.

## 5. Experimental Results — Kết quả thực nghiệm

### 5.1 Training Results

Kết quả trên tập huấn luyện:

| Model | Train MAE | Train RMSE | Train R² |
|---|---:|---:|---:|
| Linear Regression | 1133.57 | 1861.77 | 0.2228 |
| Decision Tree | 899.99 | 1521.71 | 0.4808 |
| Random Forest | 681.76 | 1303.56 | 0.6190 |
| XGBoost | 587.82 | 1091.04 | 0.7331 |

### 5.2 Testing Results

Kết quả trên tập kiểm tra:

| Model | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 1115.12 | 3371461.50 | 1836.15 | 0.2076 |
| Decision Tree | 957.51 | 2411116.24 | 1552.78 | 0.4333 |
| Random Forest | 802.74 | 2219152.70 | 1489.68 | 0.4785 |
| XGBoost | 647.07 | 1480341.55 | 1216.69 | 0.6521 |

**Experiment Run_ID:** `20261128_162232`

## 6. Model Analysis — Phân tích và so sánh

### 6.1 Linear Regression

- Có kết quả thấp nhất trong bốn mô hình.
- Test R² đạt 0.2076.
- Điều này cho thấy mô hình tuyến tính chưa mô tả tốt mối quan hệ giữa các đặc trưng và doanh thu.
- Được sử dụng làm Baseline để so sánh với các thuật toán phức tạp hơn.

### 6.2 Decision Tree Regression

- Có khả năng mô hình hóa các mối quan hệ phi tuyến.
- Test R² đạt 0.4333.
- Kết quả tốt hơn Linear Regression.
- Tuy nhiên, một cây quyết định đơn lẻ có thể nhạy cảm với dữ liệu huấn luyện.

### 6.3 Random Forest Regression

- Kết hợp nhiều cây quyết định thông qua Bootstrap Sampling và trung bình hóa kết quả dự đoán.
- Test R² đạt 0.4785.
- Kết quả tốt hơn Decision Tree.
- Việc kết hợp nhiều cây giúp mô hình ổn định hơn so với sử dụng một cây đơn lẻ.

### 6.4 XGBoost Regression

- Sử dụng Gradient Boosting để xây dựng các cây tuần tự.
- Mỗi cây mới tập trung cải thiện phần sai số còn lại từ các dự đoán trước đó.
- Đạt Test MAE thấp nhất: 647.07.
- Đạt Test RMSE thấp nhất: 1216.69.
- Đạt Test R² cao nhất: 0.6521.

XGBoost có kết quả tốt nhất trong bốn mô hình trên lần chạy này.

## 7. Overfitting Analysis — Phân tích Overfitting

So sánh Train R² và Test R²:

| Model | Train R² | Test R² | Difference |
|---|---:|---:|---:|
| Linear Regression | 0.2228 | 0.2076 | 0.0152 |
| Decision Tree | 0.4808 | 0.4333 | 0.0474 |
| Random Forest | 0.6190 | 0.4785 | 0.1405 |
| XGBoost | 0.7331 | 0.6521 | 0.0810 |

Nhận xét:

- Linear Regression có khoảng cách Train/Test nhỏ nhưng khả năng dự đoán còn hạn chế.
- Decision Tree có khoảng cách nhỏ hơn Random Forest.
- Random Forest có khoảng cách Train/Test lớn nhất trong bốn mô hình.
- XGBoost có kết quả Train và Test tốt nhất, đồng thời vẫn có sự chênh lệch giữa hai tập dữ liệu.

Các kết quả cho thấy có sự khác biệt về khả năng tổng quát hóa giữa các mô hình. Tuy nhiên, chỉ dựa vào khoảng cách Train/Test chưa đủ để kết luận chắc chắn mức độ Overfitting.

## 8. Final Conclusion — Kết luận

Dựa trên kết quả thực nghiệm, XGBoost Regression là mô hình có hiệu suất tốt nhất trong bốn thuật toán được triển khai.

Các lý do lựa chọn:

1. Có Test MAE thấp nhất, đạt 647.07.
2. Có Test MSE thấp nhất, đạt 1,480,341.55.
3. Có Test RMSE thấp nhất, đạt 1,216.69.
4. Có Test R² cao nhất, đạt 0.6521.

Do đó, XGBoost được lựa chọn là mô hình có hiệu suất dự đoán tốt nhất trong lần thực nghiệm này.

## 9. Result Storage — Lưu trữ kết quả

Kết quả thực nghiệm được lưu tại:

- `reports/metrics_summary.csv`: lưu các chỉ số đánh giá của từng mô hình.
- `reports/experiment_logs.csv`: lưu lịch sử thực nghiệm.
- `models/`: lưu các mô hình đã huấn luyện.

Các kết quả trong tài liệu này tương ứng với Run_ID `20261128_162232` trong `metrics_summary.csv`.
