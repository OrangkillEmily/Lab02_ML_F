import os
import pickle
import pandas as pd
import numpy as np
import argparse
from datetime import datetime

def load_pickle(filepath):
    """Nạp file .pkl (Mô hình hoặc Mappings)"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def prepare_features(date_str, location, age, gender, category, brand, mappings):
    """
    Biến đổi thông tin đầu vào thành vector đặc trưng 16 CHIỀU.
    Bắt buộc phải khớp đúng thứ tự cột với lúc Train trong preprocess.py
    """
    # 1. Xử lý thời gian
    dt = pd.to_datetime(date_str)
    month = dt.month
    day = dt.day
    dayofweek = dt.dayofweek

    # 2. Xử lý các biến mặc định cho kịch bản giả lập (Mock Scenario)
    quantity = 1
    discount = 15 # Giả định giảm giá 15%
    previous_purchases = 5
    review_rating = 4
    online_offline = 'Online'
    subscription = 'Yes'
    frequency = 'Monthly'

    # 3. Mã hóa Label Encoding
    gender_encoded = mappings['Gender_encode'].get(gender, -1)
    location_encoded = mappings['Location_encode'].get(location, -1)
    on_off_encoded = mappings['Online/Offline_encode'].get(online_offline, -1)
    category_encoded = mappings['Category_encode'].get(category, -1)
    brand_encoded = mappings['Brand_encode'].get(brand, -1)
    sub_encoded = mappings['Subscription Status_encode'].get(subscription, -1)
    freq_encoded = mappings['Frequency of Purchases_encode'].get(frequency, -1)
    
    # 4. Đặc trưng lịch sử
    hist_amt = mappings['location_avg_amt'].get(location, mappings['global_avg_amt'])
    
    # 5. TẠO VECTOR ĐẶC TRƯNG 
    X_input = np.array([[
        age,                    # 1. Age
        quantity,               # 2. Quantity
        discount,               # 3. Discount (%)
        previous_purchases,     # 4. Previous Purchases
        review_rating,          # 5. Review Rating
        month,                  # 6. Month
        day,                    # 7. Day
        dayofweek,              # 8. DayOfWeek
        gender_encoded,         # 9. Gender_Encoded
        location_encoded,       # 10. Location_Encoded
        on_off_encoded,         # 11. Online/Offline_Encoded
        category_encoded,       # 12. Category_Encoded
        brand_encoded,          # 13. Brand_Encoded
        sub_encoded,            # 14. Subscription Status_Encoded
        freq_encoded,           # 15. Frequency of Purchases_Encoded
        hist_amt                # 16. Location_Historical_Avg_Amount
    ]])

    return X_input, hist_amt

def main():
    # Phần giao diện Dòng lệnh (CLI)
    parser = argparse.ArgumentParser(description="Công cụ CLI dự báo chi tiêu khách hàng.")
    parser.add_argument("--date", type=str, default=datetime.today().strftime('%Y-%m-%d'), help="Ngày (YYYY-MM-DD)")
    parser.add_argument("--location", type=str, default="Mumbai", help="Thành phố (VD: Mumbai, Delhi)")
    parser.add_argument("--age", type=int, default=30, help="Tuổi khách hàng")
    parser.add_argument("--gender", type=str, default="Female", help="Giới tính (Male/Female)")
    parser.add_argument("--category", type=str, default="Clothing", help="Danh mục (VD: Clothing, Electronics)")
    parser.add_argument("--brand", type=str, default="Puma", help="Thương hiệu (VD: Puma, Nike)")
    parser.add_argument("--model", type=str, default="xgboost.pkl", help="File mô hình (VD: xgboost.pkl)")
    args = parser.parse_args()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    mappings_path = os.path.join(project_root, 'data', 'processed', 'mappings.pkl')
    model_path = os.path.join(project_root, 'models', args.model)

    if not os.path.exists(mappings_path) or not os.path.exists(model_path):
        print("[!] Thiếu file model hoặc mappings. Hãy chạy pipeline huấn luyện trước.")
        return

    mappings = load_pickle(mappings_path)
    model = load_pickle(model_path)

    # GỌI HÀM LÕI
    X_input, hist_amt = prepare_features(args.date, args.location, args.age, args.gender, args.category, args.brand, mappings)
    
    prediction_log = model.predict(X_input)[0]
    predicted_sales = max(0, np.expm1(prediction_log)) # Giải mã Logarit

    print("\n" + "="*55)
    print(" KẾT QUẢ DỰ BÁO CHI TIÊU KHÁCH HÀNG ".center(55))
    print("="*55)
    print(f" 📅 Ngày giao dịch    : {args.date}")
    print(f" 👤 Khách hàng        : {args.gender}, {args.age} tuổi")
    print(f" 📍 Vị trí & Danh mục : {args.location} | {args.category}")
    print(f" 📦 Mức chi tiêu HT   : ₹{hist_amt:,.2f} (Trung bình tại {args.location})")
    print(f" 🧠 Mô hình sử dụng   : {args.model}")
    print("-" * 55)
    print(f" 🚀 CHI TIÊU DỰ KIẾN  : ₹{predicted_sales:,.2f}")
    print("="*55 + "\n")

if __name__ == "__main__":
    main()