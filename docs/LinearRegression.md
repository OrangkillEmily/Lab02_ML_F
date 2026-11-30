
# Linear Regression — Hồi quy tuyến tính

## 1. Purpose — Mục đích

**Linear Regression** là thuật toán học máy có giám sát (*Supervised Learning*), được sử dụng để dự đoán một giá trị liên tục dựa trên mối quan hệ tuyến tính giữa các đặc trưng đầu vào và biến mục tiêu.

Trong dự án Lab02, Linear Regression được sử dụng làm mô hình cơ sở (*Baseline Model*) để dự đoán doanh thu khách hàng.

Mô hình được triển khai từ đầu bằng Python và NumPy, sử dụng phương pháp **Normal Equation** để tìm các hệ số tối ưu thay vì cập nhật trọng số qua Gradient Descent.

## 2. Input — Output

### Input

| Input | Description |
|---|---|
| `X_train` | Ma trận đặc trưng của tập huấn luyện |
| `y_train` | Giá trị mục tiêu tương ứng với tập huấn luyện |
| `fit_intercept=True` | Cho phép mô hình tính hệ số chặn (intercept) |

### Output

| Output | Description |
|---|---|
| `weights` | Vector trọng số của các đặc trưng |
| `intercept` | Hệ số chặn của mô hình |
| `y_pred` | Giá trị doanh thu dự đoán |
| `models/linear_regression.pkl` | Mô hình sau khi huấn luyện được lưu dưới dạng pickle |

## 3. How to do — Quy trình thực hiện và cơ sở toán học

### Linear Regression workflow

```text
       X_train, y_train
              |
              v
       Convert to NumPy
              |
              v
    Add intercept column (1)
              |
              v
       Normal Equation
              |
              v
     Calculate beta coefficients
              |
         +----+----+
         |         |
         v         v
      Weights   Intercept
         |         |
         +----+----+
              |
              v
        Trained Model
              |
              v
         Predict(X)
              |
              v
          y_pred
```

### Các bước thực hiện

**Step 1 — Chuẩn hóa đầu vào**

Dữ liệu đầu vào được chuyển sang NumPy Array thông qua hai hàm:

- `to_numpy_2d(X)`: chuyển dữ liệu đặc trưng thành mảng 2 chiều.
- `to_numpy_1d(y)`: chuyển biến mục tiêu thành mảng 1 chiều.

**Step 2 — Thêm hệ số chặn**

Khi `fit_intercept=True`, mô hình thêm một cột chứa giá trị 1 vào ma trận đặc trưng để tính hệ số chặn.

**Step 3 — Tính trọng số bằng Normal Equation**

Công thức:

\[
\beta=(X^TX)^{-1}X^Ty
\]

Trong code, mô hình sử dụng pseudo-inverse:

\[
\beta=(X^TX)^+X^Ty
\]

Phương pháp này được triển khai bằng:

```python
beta = np.linalg.pinv(X_design.T @ X_design) @ X_design.T @ y_np
```

Sử dụng `np.linalg.pinv()` giúp xử lý tốt hơn trường hợp ma trận không khả nghịch.

**Step 4 — Tách trọng số và hệ số chặn**

Nếu `fit_intercept=True`:

- `beta[0]` được sử dụng làm intercept.
- Các phần tử còn lại được sử dụng làm weights.

**Step 5 — Dự đoán**

Công thức dự đoán:

\[
\hat{y}=Xw+b
\]

Trong đó:

- \(X\): dữ liệu đầu vào.
- \(w\): vector trọng số.
- \(b\): hệ số chặn.
- \(\hat{y}\): giá trị dự đoán.

## 4. Hyperparameters — Các tham số

Cấu hình trong `config.yaml`:

```yaml
linear_regression: {}
```

| Parameter | Value | Description |
|---|---|---|
| `fit_intercept` | `True` | Tính hệ số chặn |
| `learning_rate` | Không sử dụng | Tham số tương thích với cấu hình cũ |
| `n_iterations` | Không sử dụng | Tham số tương thích với cấu hình cũ |

**Lưu ý:** Phiên bản Linear Regression hiện tại sử dụng Normal Equation nên không cần `learning_rate` và `n_iterations`.

## 5. Evaluation Metrics — Đánh giá mô hình

Linear Regression được đánh giá trên tập Train và Test bằng các chỉ số:

| Metric | Meaning | Evaluation |
|---|---|---|
| MAE | Sai số tuyệt đối trung bình | Càng thấp càng tốt |
| MSE | Sai số bình phương trung bình | Càng thấp càng tốt |
| RMSE | Căn bậc hai của MSE | Càng thấp càng tốt |
| R² | Mức độ giải thích biến thiên của dữ liệu | Càng gần 1 càng tốt |

Kết quả thực nghiệm được lưu trong:

`reports/metrics_summary.csv`

## 6. Code References

| File | Responsibility |
|---|---|
| `src/models/linear_regression.py` | Cài đặt thuật toán Linear Regression bằng Normal Equation |
| `src/train.py` | Khởi tạo và huấn luyện mô hình |
| `src/evaluate.py` | Dự đoán và đánh giá mô hình |
| `config.yaml` | Lưu cấu hình mô hình |
