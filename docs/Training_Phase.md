# GIAI ĐOẠN HUẤN LUYỆN MÔ HÌNH (TRAINING PHASE)

## 1. Mục tiêu

Giai đoạn Training sử dụng dữ liệu đã được tiền xử lý để huấn luyện 4 mô hình hồi quy, phục vụ bài toán dự đoán số tiền chi tiêu của khách hàng.

Các mô hình được cài đặt trong thư mục `src/models/` và được khởi tạo, huấn luyện thông qua file `src/train.py`.

## 2. Dữ liệu đầu vào

Dữ liệu được lấy từ thư mục `data/processed/`:

| File | Mô tả |
|---|---|
| `X_train.pkl` | Các đặc trưng đầu vào của tập huấn luyện |
| `y_train.pkl` | Giá trị mục tiêu tương ứng của tập huấn luyện |

Hai file này được tạo ra từ giai đoạn Preprocessing.

Nếu không tìm thấy dữ liệu huấn luyện, chương trình sẽ thông báo yêu cầu thực hiện tiền xử lý trước.

## 3. Cấu hình mô hình

Các siêu tham số được quản lý tập trung trong file `config.yaml`.

### 3.1. Linear Regression

- `fit_intercept=True`: Cho phép mô hình tính hệ số chặn (intercept).
- Sử dụng phương pháp Normal Equation để tìm các hệ số của mô hình.
- Sử dụng `np.linalg.pinv()` để tính giả nghịch đảo ma trận, hỗ trợ trường hợp ma trận không khả nghịch.

Mô hình không sử dụng Gradient Descent trong phiên bản hiện tại.

### 3.2. Decision Tree Regression

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `max_depth` | 10 | Độ sâu tối đa của cây |
| `min_samples_split` | 20 | Số mẫu tối thiểu để xem xét tiếp tục chia nút |
| `max_features` | `sqrt` | Số lượng đặc trưng được lấy mẫu để tìm điểm chia |

Mô hình xây dựng cây quyết định bằng cách tìm đặc trưng và ngưỡng chia dữ liệu phù hợp. Giá trị dự đoán tại nút lá là trung bình của các giá trị mục tiêu thuộc nút đó.

### 3.3. Random Forest Regression

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `n_trees` | 100 | Số lượng cây quyết định |
| `max_depth` | 12 | Độ sâu tối đa của mỗi cây |
| `min_samples_split` | 20 | Số mẫu tối thiểu để xem xét chia nút |
| `max_features` | `sqrt` | Số lượng đặc trưng được lấy mẫu khi tìm điểm chia |
| `n_jobs` | 2 | Số luồng xử lý song song |

Mô hình tạo nhiều cây quyết định trên các mẫu dữ liệu được lấy ngẫu nhiên có hoàn lại (Bootstrap Sampling).

Các cây được huấn luyện song song bằng thư viện Joblib. Kết quả dự đoán cuối cùng là trung bình dự đoán của tất cả các cây.

### 3.4. XGBoost

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `n_estimators` | 100 | Số lượng cây được xây dựng tuần tự |
| `learning_rate` | 0.1 | Hệ số điều chỉnh mức đóng góp của mỗi cây |
| `max_depth` | 5 | Độ sâu tối đa của mỗi cây |
| `min_samples_split` | 20 | Số mẫu tối thiểu để xem xét chia nút |
| `subsample` | 0.8 | Tỷ lệ mẫu dữ liệu được lấy ngẫu nhiên để huấn luyện mỗi cây |
| `max_features` | `sqrt` | Số lượng đặc trưng được lấy mẫu khi tìm điểm chia |

Mô hình sử dụng phương pháp Gradient Boosting:

1. Khởi tạo giá trị dự đoán ban đầu bằng trung bình của biến mục tiêu.
2. Tính phần dư giữa giá trị thực tế và giá trị dự đoán hiện tại.
3. Lấy mẫu dữ liệu theo tỷ lệ `subsample`.
4. Huấn luyện cây quyết định để dự đoán phần dư.
5. Cập nhật kết quả dự đoán bằng hệ số `learning_rate`.
6. Lặp lại quá trình cho đến khi xây dựng đủ số cây.

**Lưu ý:** Lớp `XGBoost` trong `src/models/xgboost.py` là thuật toán Gradient Boosting được tự cài đặt trong dự án, không phải mô hình được gọi trực tiếp từ thư viện XGBoost chính thức.

## 4. Quy trình huấn luyện

Quá trình huấn luyện được thực hiện trong hàm `main()` của file `src/train.py`.

Các bước thực hiện:

1. Xác định đường dẫn thư mục gốc của dự án.
2. Đọc các cấu hình từ `config.yaml`.
3. Nạp `X_train.pkl` và `y_train.pkl`.
4. Khởi tạo 4 mô hình cùng các siêu tham số tương ứng.
5. Lần lượt gọi `fit(X_train, y_train)` để huấn luyện từng mô hình.
6. Đo thời gian thực hiện của từng mô hình.
7. Lưu mô hình đã huấn luyện thành file `.pkl`.
8. Ghi thông tin thực nghiệm vào file CSV.

Các mô hình được huấn luyện lần lượt theo thứ tự:

- Linear Regression
- Decision Tree
- Random Forest
- XGBoost

## 5. Lưu mô hình

Sau khi huấn luyện thành công, các mô hình được lưu trong thư mục `models/`.

| File | Mô hình |
|---|---|
| `linear_regression.pkl` | Linear Regression |
| `decision_tree.pkl` | Decision Tree Regression |
| `random_forest.pkl` | Random Forest Regression |
| `xgboost.pkl` | XGBoost (Gradient Boosting tự cài đặt) |

Các mô hình được lưu bằng thư viện `pickle` thông qua hàm `save_model()` trong `src/train.py`.

## 6. Ghi nhận kết quả thực nghiệm

Sau khi hoàn tất huấn luyện, chương trình gọi hàm `log_experiment()` để ghi thông tin vào:

`reports/experiment_logs.csv`

Các thông tin được ghi nhận gồm:

| Trường | Ý nghĩa |
|---|---|
| `Run_ID` | Mã định danh lần chạy |
| `Timestamp` | Thời điểm thực hiện huấn luyện |
| `LR_Params` | Cấu hình Linear Regression |
| `DT_Params` | Cấu hình Decision Tree |
| `RF_Params` | Cấu hình Random Forest |
| `XGB_Params` | Cấu hình XGBoost |
| `Total_Train_Time_Sec` | Tổng thời gian huấn luyện 4 mô hình (giây) |

Thông tin `Run_ID` được lấy từ biến môi trường `LAB02_RUN_ID`. Nếu không có biến này, chương trình sử dụng giá trị `MANUAL`.

Lịch sử thực nghiệm được ghi nối tiếp vào CSV để giữ lại thông tin của các lần huấn luyện trước.

## 7. Kết quả đầu ra

Sau khi giai đoạn Training hoàn tất, hệ thống có:

- 4 mô hình đã huấn luyện trong thư mục `models/`.
- File lịch sử thực nghiệm `reports/experiment_logs.csv`.
- Thời gian huấn luyện của từng mô hình.
- Tổng thời gian huấn luyện của cả 4 mô hình.

Các mô hình đã lưu sẽ được sử dụng trong giai đoạn Evaluation để đánh giá hiệu suất trên tập Train và Test.
