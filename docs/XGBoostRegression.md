
# XGBoost Regression — Gradient Boosting hồi quy

## 1. Purpose — Mục đích

**XGBoost Regression** trong Lab02 được triển khai theo hướng Gradient Boosting, kết hợp nhiều cây quyết định theo phương pháp tuần tự.

Khác với Random Forest, các cây trong mô hình này không được huấn luyện độc lập. Mỗi cây mới được huấn luyện để dự đoán phần dư (*Residuals*) còn lại từ các dự đoán trước đó.

Mục tiêu là cải thiện dần kết quả dự đoán qua từng vòng huấn luyện.

**Lưu ý:** Đây là phiên bản Gradient Boosting tự triển khai sử dụng Decision Tree từ Lab02, không phải thư viện XGBoost chính thức.

## 2. Input — Output

### Input

| Input | Description |
|---|---|
| `X_train` | Ma trận đặc trưng huấn luyện |
| `y_train` | Giá trị mục tiêu tương ứng |
| `n_estimators` | Số lượng cây được xây dựng tuần tự |
| `learning_rate` | Tỷ lệ đóng góp của mỗi cây mới |
| `max_depth` | Độ sâu tối đa của mỗi cây |
| `min_samples_split` | Số mẫu tối thiểu để phân chia |
| `subsample` | Tỷ lệ dữ liệu được lấy mẫu để huấn luyện mỗi cây |
| `max_features` | Tập con đặc trưng được lấy mẫu khi tìm điểm chia |

### Output

| Output | Description |
|---|---|
| `base_pred` | Giá trị dự đoán ban đầu |
| `trees` | Danh sách các cây được huấn luyện tuần tự |
| `y_pred` | Giá trị dự đoán cuối cùng |
| `models/xgboost.pkl` | Mô hình đã huấn luyện |

## 3. How to do — Quy trình thực hiện và cơ sở toán học

### XGBoost workflow

```text
          X_train, y_train
                  |
                  v
       Calculate Initial Prediction
                  |
                  v
          base_pred = mean(y)
                  |
                  v
           Calculate Residuals
                  |
                  v
          Row Subsampling
                  |
                  v
        Train a Decision Tree
                  |
                  v
          Predict All Samples
                  |
                  v
       Update Current Predictions
                  |
                  v
          Calculate New Residuals
                  |
                  v
        Repeat until n_estimators
                  |
                  v
           Final Prediction
```

### Các bước thực hiện

**Step 1 — Khởi tạo dự đoán ban đầu**

Mô hình sử dụng giá trị trung bình của biến mục tiêu làm dự đoán ban đầu:

\[
F_0(x)=\frac{1}{N}\sum_{i=1}^{N}y_i
\]

Giá trị này được lưu trong `base_pred`.

**Step 2 — Tính Residuals**

Ở mỗi vòng lặp, mô hình tính phần dư giữa giá trị thực tế và giá trị dự đoán hiện tại:

\[
r_i=y_i-\hat{y}_i
\]

Trong code:

```python
residuals = y_np - current_preds
```

Residuals thể hiện phần sai lệch mà mô hình cần tiếp tục cải thiện.

**Step 3 — Subsampling**

Nếu `subsample < 1.0`, mô hình lấy ngẫu nhiên một tỷ lệ mẫu từ tập huấn luyện, không hoàn lại:

```python
idx = np.random.choice(
    n_samples,
    int(n_samples * self.subsample),
    replace=False
)
```

Sau đó, cây mới được huấn luyện trên tập dữ liệu con này.

Nếu `subsample = 1.0`, mô hình sử dụng toàn bộ dữ liệu.

**Step 4 — Huấn luyện cây mới**

Mỗi cây Decision Tree được huấn luyện để dự đoán Residuals thay vì dự đoán trực tiếp giá trị mục tiêu ban đầu.

Cây được khởi tạo với các tham số:

- `max_depth`
- `min_samples_split`
- `max_features`

**Step 5 — Cập nhật dự đoán**

Sau khi cây mới được huấn luyện, mô hình dự đoán trên toàn bộ dữ liệu huấn luyện và cập nhật kết quả:

\[
F_m(x)=F_{m-1}(x)+\eta h_m(x)
\]

Trong đó:

- \(F_m(x)\): dự đoán tại vòng lặp thứ \(m\).
- \(F_{m-1}(x)\): dự đoán trước đó.
- \(\eta\): learning rate.
- \(h_m(x)\): dự đoán từ cây mới.

**Step 6 — Lặp lại quá trình**

Các bước tính Residuals, lấy mẫu và huấn luyện cây được lặp lại cho đến khi đạt `n_estimators`.

Khi dự đoán dữ liệu mới, mô hình bắt đầu từ `base_pred` rồi cộng thêm đóng góp của từng cây:

\[
\hat{y}(x)=F_0(x)+
\eta\sum_{m=1}^{M}h_m(x)
\]

## 4. Hyperparameters — Các tham số

Cấu hình trong `config.yaml`:

```yaml
xgboost:
  n_estimators: 100
  learning_rate: 0.1
  max_depth: 5
  min_samples_split: 20
  subsample: 0.8
  max_features: 'sqrt'
```

| Parameter | Value | Description |
|---|---:|---|
| `n_estimators` | 100 | Số lượng cây được huấn luyện tuần tự |
| `learning_rate` | 0.1 | Mức đóng góp của mỗi cây vào kết quả dự đoán |
| `max_depth` | 5 | Độ sâu tối đa của mỗi cây |
| `min_samples_split` | 20 | Số mẫu tối thiểu để tiếp tục phân chia |
| `subsample` | 0.8 | Sử dụng 80% mẫu ngẫu nhiên để huấn luyện mỗi cây |
| `max_features` | `'sqrt'` | Lấy ngẫu nhiên tập con đặc trưng khi tìm điểm chia |

## 5. Evaluation Metrics — Đánh giá mô hình

XGBoost được đánh giá trên tập Train và Test bằng các chỉ số:

| Metric | Meaning | Evaluation |
|---|---|---|
| MAE | Sai số tuyệt đối trung bình | Càng thấp càng tốt |
| MSE | Sai số bình phương trung bình | Càng thấp càng tốt |
| RMSE | Căn bậc hai của MSE | Càng thấp càng tốt |
| R² | Mức độ giải thích biến thiên dữ liệu | Càng gần 1 càng tốt |

Kết quả được lưu tại `reports/metrics_summary.csv`.

## 6. Code References

| File | Responsibility |
|---|---|
| `src/models/xgboost.py` | Cài đặt Gradient Boosting, tính Residuals và cập nhật dự đoán |
| `src/models/decision_tree.py` | Cung cấp cây quyết định dùng để học Residuals |
| `src/train.py` | Khởi tạo, huấn luyện và lưu mô hình |
| `src/evaluate.py` | Đánh giá mô hình |
| `config.yaml` | Cấu hình hyperparameters |
