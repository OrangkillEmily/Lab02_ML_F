# GIAI ĐOẠN ĐÁNH GIÁ MÔ HÌNH (EVALUATION PHASE)

## 1. Mục tiêu

Giai đoạn Evaluation đánh giá hiệu suất của 4 mô hình hồi quy đã được huấn luyện, nhằm xác định mô hình có khả năng dự đoán chi tiêu tốt nhất trên dữ liệu kiểm tra.

Các mô hình được đánh giá trên cả hai tập:
- Train: Dữ liệu đã sử dụng để huấn luyện mô hình.
- Test: Dữ liệu được giữ lại để kiểm tra khả năng dự đoán trên dữ liệu chưa dùng trong huấn luyện.

## 2. Dữ liệu đầu vào

Dữ liệu được đọc từ thư mục `data/processed/`.

| File | Mô tả |
|---|---|
| `X_train.pkl` | Đặc trưng của tập Train |
| `y_train.pkl` | Giá trị mục tiêu của tập Train |
| `X_test.pkl` | Đặc trưng của tập Test |
| `y_test.pkl` | Giá trị mục tiêu của tập Test |

Các mô hình đã huấn luyện được nạp từ thư mục `models/`.

| File | Mô hình |
|---|---|
| `linear_regression.pkl` | Linear Regression |
| `decision_tree.pkl` | Decision Tree Regression |
| `random_forest.pkl` | Random Forest Regression |
| `xgboost.pkl` | XGBoost (Gradient Boosting tự cài đặt) |

Nếu không tìm thấy dữ liệu cần thiết, chương trình sẽ thông báo và dừng quá trình đánh giá.

## 3. Quy trình đánh giá

Quá trình đánh giá được thực hiện trong hàm `main()` của file `src/evaluate.py`.

Các bước thực hiện:

1. Xác định đường dẫn dữ liệu, mô hình và thư mục lưu biểu đồ.
2. Đọc dữ liệu Train và Test từ các file `.pkl`.
3. Nạp lần lượt các mô hình đã huấn luyện.
4. Sử dụng từng mô hình để dự đoán trên tập Train.
5. Chuyển giá trị thực tế và dự đoán về thang đo ban đầu.
6. Tính các chỉ số đánh giá cho tập Train.
7. Thực hiện tương tự trên tập Test.
8. Lưu kết quả đánh giá và tạo biểu đồ chẩn đoán.
9. Sắp xếp các mô hình theo Test RMSE để so sánh hiệu suất.

## 4. Chuyển đổi dữ liệu về thang đo ban đầu

Trong quá trình Preprocessing, biến mục tiêu `Purchase Amount (₹)` được biến đổi bằng hàm `log1p()`.

Vì vậy, trước khi tính các chỉ số đánh giá, chương trình sử dụng hàm `expm1()` để đưa giá trị thực tế và giá trị dự đoán về thang đo ban đầu.

Công thức:

\[
y_{\text{real}} = \operatorname{expm1}(y_{\text{log}})
\]

Trong code:

```python
y_pred_train_log = model.predict(X_train)

y_train_real = np.expm1(y_train)
y_pred_train_real = np.expm1(y_pred_train_log)
```

Việc chuyển đổi này giúp các chỉ số MAE, MSE và RMSE được tính trên đơn vị chi tiêu ban đầu (₹), thay vì trên thang logarit.

## 5. Các chỉ số đánh giá

Dự án sử dụng 4 chỉ số để đánh giá hiệu suất mô hình.

### 5.1. MAE (Mean Absolute Error)

Sai số tuyệt đối trung bình giữa giá trị thực tế và giá trị dự đoán.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

- MAE càng thấp thì sai số dự đoán trung bình càng nhỏ.
- Chỉ số có cùng đơn vị với biến mục tiêu.

### 5.2. MSE (Mean Squared Error)

Sai số bình phương trung bình giữa giá trị thực tế và giá trị dự đoán.

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

- MSE càng thấp thì mô hình dự đoán càng tốt.
- Sai số lớn bị phạt mạnh hơn do được bình phương.

### 5.3. RMSE (Root Mean Squared Error)

Căn bậc hai của MSE.

\[
RMSE = \sqrt{MSE}
\]

- RMSE càng thấp thì sai số dự đoán càng nhỏ.
- Có cùng đơn vị với biến mục tiêu.
- Được sử dụng làm tiêu chí chính để xếp hạng mô hình trong code hiện tại.

### 5.4. R2 (Coefficient of Determination)

Hệ số xác định, thể hiện mức độ mô hình giải thích sự biến thiên của biến mục tiêu.

\[
R^2 = 1-\frac{SS_{res}}{SS_{tot}}
\]

Trong đó:

- \(SS_{res}\): Tổng bình phương phần dư.
- \(SS_{tot}\): Tổng bình phương toàn phần.

R2 càng cao thì mô hình giải thích dữ liệu càng tốt.

Trong trường hợp tổng bình phương toàn phần bằng 0, hàm `calculate_r2()` trả về 0 để tránh phép chia cho 0.

## 6. So sánh Train và Test

Mỗi mô hình đều được tính các chỉ số trên cả hai tập Train và Test.

Kết quả được tổng hợp theo cấu trúc:

| Mô hình | Train MAE | Test MAE | Train MSE | Test MSE | Train RMSE | Test RMSE | Train R2 | Test R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression | ... | ... | ... | ... | ... | ... | ... | ... |
| Decision Tree | ... | ... | ... | ... | ... | ... | ... | ... |
| Random Forest | ... | ... | ... | ... | ... | ... | ... | ... |
| XGBoost | ... | ... | ... | ... | ... | ... | ... | ... |

Việc so sánh hai tập dữ liệu giúp đánh giá khả năng tổng quát hóa của mô hình.

- Nếu kết quả Train và Test gần nhau, mô hình có hiệu suất tương đối ổn định trên hai tập.
- Nếu sai số Train thấp nhưng sai số Test cao, mô hình có thể đang gặp hiện tượng Overfitting.

## 7. Lựa chọn mô hình tốt nhất

Trong `src/evaluate.py`, các mô hình được sắp xếp theo Test RMSE tăng dần:

```python
results_df = results_df.sort_values(
    by='Test RMSE'
).reset_index(drop=True)
```

Mô hình đứng đầu bảng có Test RMSE thấp nhất và được lựa chọn là mô hình tốt nhất theo tiêu chí này.

Ngoài ra, chương trình có kiểm tra dấu hiệu Overfitting:

```python
if best_test_rmse > best_train_rmse * 1.5:
    print("CẢNH BÁO: Mô hình tốt nhất đang có dấu hiệu Overfitting")
```

Nếu Test RMSE lớn hơn 1.5 lần Train RMSE, chương trình đưa ra cảnh báo để người thực hiện xem xét điều chỉnh các siêu tham số như `max_depth` hoặc `min_samples_split`.

**Lưu ý:** Code hiện tại chọn mô hình theo Test RMSE, nhưng dòng thông báo kết luận lại hiển thị Test R2. Hai chỉ số này có ý nghĩa khác nhau; khi đọc kết quả cần căn cứ vào tiêu chí xếp hạng Test RMSE.

## 8. Biểu đồ chẩn đoán

Hàm `plot_diagnostic()` tạo hai biểu đồ cho mỗi mô hình trên cả tập Train và Test.

### 8.1. Biểu đồ Thực tế và Dự đoán (Actual vs Predicted)

- Trục X: Giá trị thực tế.
- Trục Y: Giá trị dự đoán.
- Đường nét đứt: Đường tham chiếu thể hiện dự đoán bằng giá trị thực tế.

Các điểm dữ liệu càng gần đường tham chiếu thì dự đoán càng gần giá trị thực tế.

### 8.2. Biểu đồ Phần dư (Residuals)

Phần dư được tính bằng:

\[
Residual = y_{\text{true}}-y_{\text{pred}}
\]

- Trục X: Giá trị dự đoán.
- Trục Y: Phần dư.
- Đường ngang tại 0: Mốc sai số bằng 0.

Biểu đồ giúp quan sát mức độ phân bố sai số và phát hiện những xu hướng sai lệch trong dự đoán.

Mỗi mô hình tạo biểu đồ riêng cho Train và Test.

## 9. Kết quả đầu ra

Sau khi đánh giá, chương trình lưu các kết quả sau:

| Đường dẫn | Nội dung |
|---|---|
| `reports/metrics_summary.csv` | Lưu các chỉ số đánh giá của từng mô hình theo Run_ID |
| `docs/images/` | Lưu các biểu đồ chẩn đoán Actual vs Predicted và Residuals |

Tên biểu đồ được tạo theo cấu trúc:

```text
diagnostic_<model_name>_<dataset_name>.png
```

Ví dụ:

```text
diagnostic_linear_regression_train.png
diagnostic_linear_regression_test.png
diagnostic_random_forest_train.png
diagnostic_random_forest_test.png
```

Các kết quả này được sử dụng để so sánh mô hình và phục vụ quá trình tạo báo cáo thực nghiệm.
