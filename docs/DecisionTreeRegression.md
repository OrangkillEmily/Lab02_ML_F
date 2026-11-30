
# Decision Tree Regression — Cây quyết định hồi quy

## 1. Purpose — Mục đích

**Decision Tree Regression** là thuật toán học máy có giám sát, sử dụng cấu trúc cây để chia dữ liệu thành các nhóm nhỏ dựa trên điều kiện của các đặc trưng.

Trong Lab02, Decision Tree Regression được triển khai từ đầu bằng Python và NumPy, sử dụng cấu trúc Node để xây dựng cây và đưa ra dự đoán.

Mục tiêu của mô hình là tìm các đặc trưng và ngưỡng phân chia phù hợp để giảm sai số dự đoán doanh thu khách hàng.

## 2. Input — Output

### Input

| Input | Description |
|---|---|
| `X_train` | Ma trận đặc trưng huấn luyện |
| `y_train` | Giá trị mục tiêu tương ứng |
| `max_depth` | Độ sâu tối đa của cây |
| `min_samples_split` | Số lượng mẫu tối thiểu để tiếp tục phân chia |
| `max_features` | Số lượng đặc trưng được lấy mẫu khi tìm điểm chia |

### Output

| Output | Description |
|---|---|
| `root` | Node gốc của cây quyết định |
| `Node` | Cấu trúc lưu thông tin nút và các nhánh |
| `y_pred` | Giá trị dự đoán tại các nút lá |
| `models/decision_tree.pkl` | Mô hình đã huấn luyện |

## 3. How to do — Quy trình thực hiện và cơ sở toán học

### Decision Tree workflow

```text
          X_train, y_train
                 |
                 v
           Build Tree
                 |
                 v
       Check stopping conditions
                 |
          +------+------+
          |             |
       Continue        Stop
          |             |
          v             v
    Find best split   Create leaf
          |
          v
    Select feature
    and threshold
          |
          v
     Split the data
       /       \
      v         v
   Left       Right
   subtree    subtree
      |         |
      +----+----+
           |
           v
       Trained Tree
           |
           v
         Predict
```

### Các bước thực hiện

**Step 1 — Khởi tạo cây**

Mỗi nút được biểu diễn bởi lớp `Node`, bao gồm:

- `feature`: chỉ số đặc trưng dùng để phân chia.
- `threshold`: ngưỡng phân chia.
- `left`: nút con bên trái.
- `right`: nút con bên phải.
- `value`: giá trị dự đoán tại nút lá.

**Step 2 — Kiểm tra điều kiện dừng**

Cây tiếp tục phân chia khi:

- Số lượng mẫu đạt điều kiện `min_samples_split`.
- Độ sâu hiện tại nhỏ hơn `max_depth`.
- Tìm được điểm phân chia hợp lệ.

Nếu không thỏa mãn, nút hiện tại trở thành nút lá.

Giá trị dự đoán tại nút lá là trung bình của các giá trị mục tiêu:

\[
\hat{y}_{leaf}=\frac{1}{N}\sum_{i=1}^{N}y_i
\]

**Step 3 — Tìm đặc trưng và ngưỡng phân chia tốt nhất**

Mô hình lần lượt xét các đặc trưng.

Với mỗi đặc trưng:

1. Sắp xếp các giá trị theo thứ tự tăng dần.
2. Xác định các vị trí có hai giá trị liền kề khác nhau.
3. Tính điểm cho từng vị trí phân chia.
4. Chọn vị trí có điểm cao nhất.

Công thức điểm phân chia được sử dụng trong code:

\[
Score=
\frac{(\sum y_L)^2}{N_L}
+
\frac{(\sum y_R)^2}{N_R}
\]

Trong đó:

- \(N_L\): số mẫu bên trái.
- \(N_R\): số mẫu bên phải.
- \(\sum y_L\): tổng giá trị mục tiêu bên trái.
- \(\sum y_R\): tổng giá trị mục tiêu bên phải.

Việc tối đa hóa Score tương đương với giảm tổng sai số bình phương trong hai nhóm, vì tổng bình phương giá trị mục tiêu của toàn bộ nút là hằng số.

**Step 4 — Chia dữ liệu**

Ngưỡng phân chia được tính bằng trung bình hai giá trị liền kề:

\[
Threshold=\frac{x_i+x_{i+1}}{2}
\]

Dữ liệu được chia thành hai nhánh:

- Nhánh trái: \(X_j \leq Threshold\).
- Nhánh phải: \(X_j > Threshold\).

Quá trình được thực hiện đệ quy cho hai nhánh.

**Step 5 — Dự đoán**

Khi nhận dữ liệu mới, mô hình bắt đầu từ Node gốc và kiểm tra điều kiện tại từng nút.

- Nếu giá trị đặc trưng nhỏ hơn hoặc bằng ngưỡng, đi sang trái.
- Nếu lớn hơn ngưỡng, đi sang phải.
- Khi đến nút lá, trả về giá trị `value`.

## 4. Hyperparameters — Các tham số

Cấu hình trong `config.yaml`:

```yaml
decision_tree:
  max_depth: 10
  min_samples_split: 20
  max_features: 'sqrt'
```

| Parameter | Value | Description |
|---|---:|---|
| `max_depth` | 10 | Độ sâu tối đa của cây |
| `min_samples_split` | 20 | Số mẫu tối thiểu để tiếp tục phân chia |
| `max_features` | `'sqrt'` | Lấy ngẫu nhiên số đặc trưng bằng căn bậc hai tổng số đặc trưng tại mỗi lần tìm điểm chia |

**Lưu ý:** Nếu `max_features='sqrt'`, mô hình lấy ngẫu nhiên một tập con đặc trưng để tìm điểm phân chia tốt nhất.

## 5. Evaluation Metrics — Đánh giá mô hình

Mô hình được đánh giá trên tập Train và Test bằng:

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
| `src/models/decision_tree.py` | Cài đặt Node, xây dựng cây, tìm điểm chia và dự đoán |
| `src/train.py` | Khởi tạo và huấn luyện Decision Tree |
| `src/evaluate.py` | Đánh giá mô hình |
| `config.yaml` | Cấu hình hyperparameters |
