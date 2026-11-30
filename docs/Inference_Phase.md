# GIAI ĐOẠN DỰ ĐOÁN (INFERENCE PHASE)

## 1. Mục tiêu

Giai đoạn Inference sử dụng mô hình đã được huấn luyện để dự đoán số tiền chi tiêu của một giao dịch mới dựa trên thông tin khách hàng và sản phẩm.

Chương trình được triển khai trong file `src/predict.py`, hỗ trợ thực hiện dự đoán thông qua giao diện dòng lệnh (CLI).

## 2. Dữ liệu đầu vào

Người dùng cung cấp các thông tin sau:

| Tham số | Ý nghĩa | Giá trị mặc định |
|---|---|---|
| `--date` | Ngày giao dịch | Ngày hiện tại |
| `--location` | Khu vực của khách hàng | Mumbai |
| `--age` | Độ tuổi khách hàng | 30 |
| `--gender` | Giới tính khách hàng | Female |
| `--category` | Danh mục sản phẩm | Clothing |
| `--brand` | Thương hiệu sản phẩm | Puma |
| `--model` | File mô hình sử dụng | xgboost.pkl |

Ngoài ra, chương trình cần hai file đã được tạo từ các giai đoạn trước:

- `models/<model_name>.pkl`: Mô hình đã huấn luyện.
- `data/processed/mappings.pkl`: Các bảng ánh xạ và giá trị thống kê được tạo trong quá trình tiền xử lý.

## 3. Quy trình xử lý

Quá trình dự đoán được thực hiện qua các bước sau:

### Bước 1. Nạp mô hình và dữ liệu ánh xạ

Chương trình sử dụng hàm `load_pickle()` để đọc:

- Mô hình đã huấn luyện từ thư mục `models/`.
- Các bảng ánh xạ từ file `mappings.pkl`.

Nếu thiếu một trong hai file, chương trình thông báo:

```text
[!] Thiếu file model hoặc mappings. Hãy chạy pipeline huấn luyện trước.
```

Sau đó kết thúc quá trình dự đoán.

### Bước 2. Xử lý thông tin thời gian

Ngày giao dịch được chuyển thành kiểu dữ liệu datetime bằng `pd.to_datetime()`.

Từ ngày giao dịch, chương trình trích xuất ba đặc trưng:

- `Month`: Tháng giao dịch.
- `Day`: Ngày trong tháng.
- `DayOfWeek`: Thứ trong tuần.

Các đặc trưng này phải có cùng cách tính với giai đoạn Preprocessing.

### Bước 3. Thiết lập các giá trị giả định

Do giao diện CLI chỉ yêu cầu người dùng nhập một số thông tin cơ bản, các đặc trưng còn lại được thiết lập bằng giá trị mặc định trong hàm `prepare_features()`.

| Đặc trưng | Giá trị giả định |
|---|---:|
| Quantity | 1 |
| Discount | 15 |
| Previous Purchases | 5 |
| Review Rating | 4 |
| Online/Offline | Online |
| Subscription Status | Yes |
| Frequency of Purchases | Monthly |

Các giá trị này được sử dụng để tạo một kịch bản giao dịch giả lập.

### Bước 4. Mã hóa các biến phân loại

Các biến phân loại được chuyển thành giá trị số bằng những bảng ánh xạ trong `mappings.pkl`.

Các biến được mã hóa gồm:

- Gender
- Location
- Online/Offline
- Category
- Brand
- Subscription Status
- Frequency of Purchases

Nếu giá trị đầu vào không tồn tại trong bảng ánh xạ, chương trình gán giá trị `-1`.

### Bước 5. Tạo đặc trưng chi tiêu lịch sử

Chương trình lấy mức chi tiêu trung bình lịch sử theo khu vực từ `mappings.pkl`.

```python
hist_amt = mappings['location_avg_amt'].get(
    location,
    mappings['global_avg_amt']
)
```

Nếu khu vực chưa có trong dữ liệu huấn luyện, chương trình sử dụng mức chi tiêu trung bình toàn bộ tập Train (`global_avg_amt`).

### Bước 6. Tạo vector đặc trưng

Hàm `prepare_features()` tạo vector đầu vào gồm 16 đặc trưng theo đúng thứ tự đã sử dụng khi huấn luyện mô hình.

| STT | Đặc trưng |
|---:|---|
| 1 | Age |
| 2 | Quantity |
| 3 | Discount |
| 4 | Previous Purchases |
| 5 | Review Rating |
| 6 | Month |
| 7 | Day |
| 8 | DayOfWeek |
| 9 | Gender_Encoded |
| 10 | Location_Encoded |
| 11 | Online/Offline_Encoded |
| 12 | Category_Encoded |
| 13 | Brand_Encoded |
| 14 | Subscription Status_Encoded |
| 15 | Frequency of Purchases_Encoded |
| 16 | Location_Historical_Avg_Amount |

Vector được tạo dưới dạng mảng NumPy có kích thước `(1, 16)` để đưa vào mô hình dự đoán.

**Lưu ý:** Thứ tự và cách tạo 16 đặc trưng phải khớp với giai đoạn Training. Nếu thứ tự không chính xác, mô hình có thể nhận sai ý nghĩa của các đặc trưng.

## 4. Thực hiện dự đoán

Sau khi tạo vector đặc trưng, chương trình gọi:

```python
prediction_log = model.predict(X_input)[0]
```

Mô hình trả về kết quả dự đoán trên thang logarit vì biến mục tiêu đã được biến đổi bằng `log1p()` trong giai đoạn Preprocessing.

Do đó, chương trình sử dụng `np.expm1()` để chuyển kết quả về thang đo chi tiêu ban đầu:

```python
predicted_sales = max(0, np.expm1(prediction_log))
```

Trong đó:

- `np.expm1()`: Chuyển giá trị từ thang logarit về thang đo ban đầu.
- `max(0, ...)`: Đảm bảo kết quả dự đoán không âm.

## 5. Hiển thị kết quả

Sau khi dự đoán thành công, chương trình hiển thị:

- Ngày giao dịch.
- Giới tính và độ tuổi khách hàng.
- Khu vực và danh mục sản phẩm.
- Mức chi tiêu trung bình lịch sử của khu vực.
- Tên mô hình được sử dụng.
- Số tiền chi tiêu dự kiến.

Kết quả chi tiêu được hiển thị theo đơn vị Rupee (₹).

## 6. Cách chạy chương trình

Thực hiện lệnh sau tại thư mục gốc của dự án:

```bash
python -m src.predict --date 2026-11-15 --location Mumbai --age 30 --gender Female --category Clothing --brand Puma --model xgboost.pkl
```

Có thể thay đổi các tham số để thử nghiệm những thông tin đầu vào khác nhau.

Nếu không truyền tham số, chương trình sẽ sử dụng các giá trị mặc định đã khai báo trong `argparse`.

## 7. Các chức năng dự đoán bổ sung

Ngoài chức năng dự đoán chi tiêu bằng CLI, dự án còn tích hợp ba chức năng trong ứng dụng Streamlit (`app.py`).

### 7.1. Dự đoán chi tiêu

Cho phép người dùng nhập thông tin khách hàng và giao dịch, lựa chọn mô hình hồi quy và xem kết quả dự đoán.

Chức năng này sử dụng lại hàm `prepare_features()` trong `src/predict.py`.

### 7.2. Dự báo tổng chi tiêu trong 7 ngày tiếp theo

Sử dụng phương pháp Tự hồi quy (Autoregressive - AR).

Quy trình:
1. Tính tổng chi tiêu theo từng ngày.
2. Tạo dữ liệu đầu vào theo cửa sổ trượt với `lag = 7`.
3. Huấn luyện mô hình Linear Regression trên dữ liệu chuỗi thời gian.
4. Dự đoán lần lượt 7 ngày tiếp theo theo phương pháp đệ quy.

Chức năng được triển khai trong `src/models/arima.py`.

### 7.3. Gợi ý sản phẩm

Sử dụng phương pháp User-Based Collaborative Filtering kết hợp Cosine Similarity.

Quy trình:
1. Xây dựng ma trận User-Item từ điểm đánh giá sản phẩm.
2. Tính độ tương đồng giữa khách hàng mục tiêu và những khách hàng khác.
3. Tìm các khách hàng có sở thích tương tự.
4. Đề xuất những sản phẩm khách hàng mục tiêu chưa mua.
5. Sắp xếp và lấy Top 5 sản phẩm có điểm gợi ý cao nhất.

Chức năng được triển khai trong `src/models/recommender.py`.

## 8. Kết quả đầu ra

Kết quả của giai đoạn Inference là số tiền chi tiêu dự kiến cho giao dịch mới.

Đối với ứng dụng Streamlit, người dùng còn có thể xem:

- Kết quả dự đoán chi tiêu.
- Biểu đồ và bảng dự báo tổng chi tiêu 7 ngày tiếp theo.
- Danh sách sản phẩm được đề xuất cho khách hàng.
