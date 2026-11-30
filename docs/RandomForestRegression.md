
# Random Forest Regression — Rừng ngẫu nhiên hồi quy

## 1. Purpose — Mục đích

**Random Forest Regression** là thuật toán học máy tổ hợp (*Ensemble Learning*), kết hợp nhiều cây quyết định để tạo ra một mô hình dự đoán ổn định hơn.

Trong Lab02, Random Forest được xây dựng từ nhiều cây Decision Tree. Mỗi cây được huấn luyện trên một tập dữ liệu Bootstrap khác nhau và sử dụng một tập con đặc trưng ngẫu nhiên.

Kết quả dự đoán cuối cùng được tính bằng trung bình dự đoán của tất cả các cây.

## 2. Input — Output

### Input

| Input | Description |
|---|---|
| `X_train` | Ma trận đặc trưng huấn luyện |
| `y_train` | Giá trị mục tiêu tương ứng |
| `n_trees` | Số lượng cây trong rừng |
| `max_depth` | Độ sâu tối đa của mỗi cây |
| `min_samples_split` | Số mẫu tối thiểu để phân chia |
| `max_features` | Số đặc trưng được lấy mẫu khi tìm điểm chia |

### Output

| Output | Description |
|---|---|
| `trees` | Danh sách các cây quyết định đã huấn luyện |
| `y_pred` | Giá trị dự đoán cuối cùng |
| `models/random_forest.pkl` | Mô hình Random Forest đã huấn luyện |

## 3. How to do — Quy trình thực hiện và cơ sở toán học

### Random Forest workflow

```text
            X_train, y_train
                    |
                    v
             Bootstrap Sampling
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
      Sample 1    Sample 2    Sample N
        |           |           |
        v           v           v
      Tree 1      Tree 2      Tree N
        |           |           |
        +-----------+-----------+
                    |
                    v
             Trained Forest
                    |
                    v
          Predict using all trees
                    |
                    v
             Average predictions
                    |
                    v
                  y_pred
```

### Các bước thực hiện

**Step 1 — Bootstrap Sampling**

Từ tập dữ liệu huấn luyện ban đầu, mô hình tạo ra nhiều tập dữ liệu con bằng cách lấy mẫu ngẫu nhiên có hoàn lại (*sampling with replacement*).

Nếu tập dữ liệu có \(N\) mẫu, mỗi tập Bootstrap cũng có \(N\) mẫu.

Công thức lấy mẫu:

\[
D_b=Bootstrap(D)
\]

Một mẫu có thể xuất hiện nhiều lần hoặc không xuất hiện trong một tập Bootstrap.

**Step 2 — Xây dựng các cây quyết định**

Với mỗi tập Bootstrap, mô hình khởi tạo một Decision Tree.

Các cây được xây dựng độc lập với nhau và sử dụng chung thuật toán được triển khai trong:

`src/models/decision_tree.py`

Tại mỗi nút phân chia, mô hình chỉ xét một tập con đặc trưng được chọn ngẫu nhiên thông qua `max_features`.

**Step 3 — Huấn luyện song song**

Lab02 sử dụng thư viện Joblib để huấn luyện các cây:

```python
self.trees = Parallel(n_jobs=self.n_jobs, require='sharedmem')(
    delayed(self._train_single_tree)(X_np, y_np)
    for _ in range(self.n_trees)
)
```

Trong đó:

- `Parallel`: thực hiện các công việc song song.
- `delayed`: đóng gói hàm cần thực hiện.
- `n_jobs`: số lượng công việc được chạy song song.

**Step 4 — Tổng hợp dự đoán**

Khi dự đoán, mỗi cây đưa ra một kết quả riêng.

Kết quả cuối cùng là trung bình cộng dự đoán của tất cả các cây:

\[
\hat{y}_{RF}(x)=
\frac{1}{B}\sum_{b=1}^{B}T_b(x)
\]

Trong đó:

- \(B\): số lượng cây.
- \(T_b(x)\): dự đoán của cây thứ \(b\).
- \(\hat{y}_{RF}(x)\): dự đoán cuối cùng của Random Forest.

Việc kết hợp nhiều cây giúp giảm sự phụ thuộc vào một cây riêng lẻ và có thể làm giảm phương sai của mô hình.

## 4. Hyperparameters — Các tham số

Cấu hình trong `config.yaml`:

```yaml
random_forest:
  n_trees: 100
  max_depth: 12
  min_samples_split: 20
  max_features: 'sqrt'
```

| Parameter | Value | Description |
|---|---:|---|
| `n_trees` | 100 | Số lượng cây quyết định |
| `max_depth` | 12 | Độ sâu tối đa của mỗi cây |
| `min_samples_split` | 20 | Số mẫu tối thiểu để phân chia |
| `max_features` | `'sqrt'` | Lấy ngẫu nhiên tập con đặc trưng khi tìm điểm chia |
| `n_jobs` | 2 | Số lượng công việc huấn luyện song song được cấu hình trong `train.py` |

## 5. Evaluation Metrics — Đánh giá mô hình

Random Forest được đánh giá trên tập Train và Test bằng các chỉ số:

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
| `src/models/random_forest.py` | Bootstrap Sampling, huấn luyện nhiều cây và tổng hợp dự đoán |
| `src/models/decision_tree.py` | Thuật toán xây dựng từng cây quyết định |
| `src/train.py` | Khởi tạo, huấn luyện và lưu Random Forest |
| `src/evaluate.py` | Đánh giá mô hình |
| `config.yaml` | Cấu hình hyperparameters |
