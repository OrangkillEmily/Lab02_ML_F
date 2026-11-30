# LAB02 - DỰ BÁO CHI TIÊU KHÁCH HÀNG

## 1. Mục tiêu dự án

Xây dựng hệ thống phân tích hành vi mua sắm, dự báo số tiền chi tiêu của khách hàng và hỗ trợ một số chức năng trong lĩnh vực bán lẻ.

Dự án tập trung vào việc ứng dụng các thuật toán Machine Learning để phân tích dữ liệu, huấn luyện mô hình hồi quy và đưa ra dự đoán dựa trên thông tin khách hàng và giao dịch.

Ngoài chức năng dự đoán chi tiêu, hệ thống còn tích hợp dự báo chuỗi thời gian và gợi ý sản phẩm.

## 2. Tập dữ liệu

- **Tên file:** `customer_shopping_behavior.csv`
- **Đường dẫn:** `data/raw/customer_shopping_behavior.csv`
- **Biến mục tiêu:** `Purchase Amount (₹)`.
- **Các đặc trưng:** Thông tin khách hàng, giao dịch, sản phẩm, khuyến mãi và thời gian.

Tập dữ liệu được đóng gói cùng dự án và sử dụng làm dữ liệu đầu vào cho quá trình phân tích, tiền xử lý và huấn luyện mô hình.

## 3. Dữ liệu đầu vào và đầu ra

### 3.1. Dữ liệu đầu vào

- Dữ liệu lịch sử mua sắm của khách hàng.
- Thông tin về khách hàng và giao dịch.
- Thông tin sản phẩm, thương hiệu và danh mục sản phẩm.
- Thông tin thời gian và địa điểm mua sắm.

### 3.2. Kết quả đầu ra

- Dữ liệu sau tiền xử lý:
  - `X_train.pkl`
  - `X_test.pkl`
  - `y_train.pkl`
  - `y_test.pkl`
  - `mappings.pkl`
- Các mô hình hồi quy đã huấn luyện được lưu trong thư mục `models/`.
- Các chỉ số đánh giá mô hình: MAE, MSE, RMSE và R2.
- Kết quả dự đoán chi tiêu của khách hàng.
- Kết quả dự báo tổng chi tiêu trong 7 ngày tiếp theo.
- Danh sách sản phẩm được gợi ý cho khách hàng.
- Báo cáo thực nghiệm được lưu theo từng `Run_ID`.

## 4. Quy trình thực hiện

Dự án được tổ chức thành các giai đoạn chính:

### Bước 1. Phân tích dữ liệu (EDA)

Thực hiện khám phá dữ liệu ban đầu nhằm hiểu đặc điểm của tập dữ liệu.

Các nội dung chính:
- Thống kê mô tả dữ liệu.
- Phân tích các giá trị ngoại lệ.
- Phân tích mối tương quan giữa các đặc trưng.
- Xác định các sản phẩm bán chạy.
- Phân tích xu hướng chi tiêu theo thời gian.

### Bước 2. Tiền xử lý dữ liệu (Preprocessing)

Làm sạch và chuyển đổi dữ liệu để phù hợp với quá trình huấn luyện mô hình.

Các công việc chính:
- Xử lý các giá trị còn thiếu.
- Trích xuất đặc trưng thời gian gồm Month, Day và DayOfWeek.
- Chia dữ liệu thành tập Train và Test.
- Mã hóa các biến phân loại.
- Tạo đặc trưng chi tiêu trung bình lịch sử theo Location.

Các thông tin mã hóa và giá trị thống kê được xây dựng từ tập Train, sau đó áp dụng cho tập Test nhằm hạn chế hiện tượng rò rỉ dữ liệu (Data Leakage).

### Bước 3. Huấn luyện mô hình (Training)

Sử dụng 4 thuật toán hồi quy để huấn luyện và dự đoán số tiền chi tiêu:

- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- XGBoost (Gradient Boosting tự cài đặt trong dự án)

Các siêu tham số được cấu hình trong file `config.yaml`.

Sau khi huấn luyện, các mô hình được lưu dưới dạng file `.pkl` trong thư mục `models/`.

### Bước 4. Đánh giá mô hình (Evaluation)

Đánh giá hiệu suất của các mô hình trên cả tập Train và Test.

Các chỉ số được sử dụng:

- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R2 (Coefficient of Determination)

Kết quả được tổng hợp để so sánh hiệu suất giữa các mô hình. Mô hình có Test RMSE thấp hơn được ưu tiên khi lựa chọn mô hình tốt nhất.

### Bước 5. Dự đoán (Inference)

Sử dụng mô hình đã huấn luyện để dự đoán chi tiêu cho một giao dịch mới.

Thông tin đầu vào gồm:
- Ngày giao dịch.
- Khu vực.
- Độ tuổi.
- Giới tính.
- Danh mục sản phẩm.
- Thương hiệu.

Dữ liệu đầu vào được chuyển đổi bằng các bảng ánh xạ đã lưu trong `mappings.pkl`, sau đó đưa vào mô hình để thực hiện dự đoán.

### Bước 6. Báo cáo và theo dõi (Reporting)

Mỗi lần chạy Pipeline được cấp một mã định danh duy nhất là `Run_ID`.

Hệ thống sử dụng mã này để:
- Theo dõi trạng thái thực hiện từng giai đoạn.
- Lưu nhật ký hoạt động.
- Quản lý kết quả đánh giá mô hình.
- Lưu các biểu đồ theo từng lần chạy.
- Tạo báo cáo định dạng Markdown, HTML và PDF.

## 5. Các thuật toán và mô-đun sử dụng

### 5.1. Các mô hình hồi quy

| Mô hình | Chức năng |
|---|---|
| Linear Regression | Dự đoán giá trị chi tiêu dựa trên mối quan hệ tuyến tính giữa các đặc trưng và biến mục tiêu. |
| Decision Tree Regression | Dự đoán chi tiêu bằng cách phân chia dữ liệu thành các nhánh dựa trên đặc trưng và ngưỡng. |
| Random Forest Regression | Kết hợp nhiều cây quyết định được huấn luyện trên các mẫu dữ liệu khác nhau để đưa ra dự đoán. |
| XGBoost | Sử dụng phương pháp Gradient Boosting, xây dựng các mô hình tuần tự để cải thiện kết quả dự đoán. |

**Lưu ý:** Mô-đun `src/models/xgboost.py` là phần cài đặt Gradient Boosting của dự án, không phải cách sử dụng trực tiếp thư viện XGBoost chính thức.

### 5.2. Các mô-đun bổ sung

Ngoài các mô hình hồi quy, dự án còn có hai chức năng bổ sung:

- **Dự báo chuỗi thời gian:** Mô-đun `src/models/arima.py` sử dụng phương pháp tự hồi quy (Autoregressive) kết hợp Linear Regression để dự báo tổng chi tiêu trong 7 ngày tiếp theo.
- **Gợi ý sản phẩm:** Mô-đun `src/models/recommender.py` sử dụng Collaborative Filtering và Cosine Similarity dựa trên ma trận đánh giá của khách hàng để đề xuất sản phẩm.

## 6. Các chỉ số đánh giá

| Chỉ số | Ý nghĩa |
|---|---|
| MAE | Sai số tuyệt đối trung bình giữa giá trị thực tế và giá trị dự đoán. |
| MSE | Trung bình bình phương sai số giữa giá trị thực tế và giá trị dự đoán. |
| RMSE | Căn bậc hai của MSE, có cùng đơn vị với biến mục tiêu. |
| R2 | Đo lường mức độ mô hình giải thích sự biến thiên của biến mục tiêu. |

Trong đó:
- MAE, MSE và RMSE càng thấp thì sai số dự đoán càng nhỏ.
- R2 càng cao thì mô hình giải thích dữ liệu càng tốt.

## 7. Khả năng tái lập thực nghiệm

Các siêu tham số của mô hình được quản lý tập trung trong file `config.yaml`.

Để thực hiện toàn bộ quy trình, chạy lệnh:

```bash
python -m src.pipeline
```

Mỗi lần chạy sẽ tạo một `Run_ID` riêng để quản lý:
- Nhật ký thực thi trong `logs/`.
- Trạng thái Pipeline trong `progress_results/`.
- Biểu đồ trong `reports/figures/`.
- Kết quả đánh giá trong `reports/`.
- Báo cáo thực nghiệm tương ứng với lần chạy.

Việc sử dụng `Run_ID` giúp phân biệt và truy xuất kết quả của từng lần thực nghiệm.
