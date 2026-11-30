import os
import pandas as pd
import numpy as np
import pickle
import sys

from src.utils import train_test_split_custom

# Configure UTF-8 encoding
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# Cập nhật danh sách Cột Cấm: Ngăn chặn tuyệt đối việc rò rỉ biến mục tiêu hoặc ID vào tập huấn luyện
FORBIDDEN_COLUMNS = ['Transaction ID', 'Customer ID', 'Item Purchased', 'Purchase Amount (₹)']

def clean_data(df):
    print("Đang làm sạch dữ liệu: Xử lý missing values...")
    # Điền khuyết cho các cột của Dataset mới
    df['Online Store'] = df['Online Store'].fillna('Offline/In-Store')
    df['Festival/Sale'] = df['Festival/Sale'].fillna('Standard Day')
    df['Delivery Speed'] = df['Delivery Speed'].fillna('Not Applicable')
    df['Size'] = df['Size'].fillna('Standard/Free Size')
    return df

def add_time_features(df):
    print("Đang trích xuất đặc trưng thời gian...")
    df['Purchase Date'] = pd.to_datetime(df['Purchase Date'])
    df['Month'] = df['Purchase Date'].dt.month
    df['Day'] = df['Purchase Date'].dt.day
    df['DayOfWeek'] = df['Purchase Date'].dt.dayofweek
    return df

def add_aggregate_features_and_encode(train_df, test_df):
    """
    Tính toán đặc trưng trung bình và Label Encoding 
    CHỈ từ tập Train, sau đó áp dụng sang tập Test để chống Data Leakage tuyệt đối.
    """
    print("Đang mã hóa và tạo đặc trưng Lịch sử (Aggregate Features)...")
    train = train_df.copy()
    test = test_df.copy()
    mappings = {}
    
    # 1. Mã hóa các biến Phân loại (Categorical)
    categorical_cols = [
        'Gender', 'Location', 'Online/Offline', 
        'Category', 'Brand', 'Subscription Status', 'Frequency of Purchases'
    ]
    
    for col in categorical_cols:
        # Lấy từ vựng chỉ từ tập Train
        unique_vals = train[col].unique()
        val_to_int = {val: idx for idx, val in enumerate(unique_vals)}
        mappings[f'{col}_encode'] = val_to_int
        
        # Map vào Train và Test. Nếu Test có giá trị lạ (chưa từng thấy ở Train), gom thành -1
        train[f'{col}_Encoded'] = train[col].map(val_to_int).fillna(-1).astype(int)
        test[f'{col}_Encoded'] = test[col].map(val_to_int).fillna(-1).astype(int)
    
    # 2. Đặc trưng mới: Mức chi tiêu trung bình lịch sử theo Khu vực (Location)
    location_avg_amt = train.groupby('Location')['Purchase Amount (₹)'].mean().to_dict()
    global_avg_amt = float(train['Purchase Amount (₹)'].mean()) 
    
    mappings['location_avg_amt'] = location_avg_amt
    mappings['global_avg_amt'] = global_avg_amt

    for df in [train, test]:
        df['Location_Historical_Avg_Amount'] = df['Location'].map(location_avg_amt).fillna(global_avg_amt)
        
    return train, test, mappings

def assert_no_leakage(feature_columns):
    """Lập trình phòng thủ (Defensive Programming) - Ngăn chặn rò rỉ dữ liệu"""
    for col in FORBIDDEN_COLUMNS:
        assert col not in feature_columns, f"[!] LỖI BẢO MẬT: Cột '{col}' bị lọt vào tập tính toán!"
    print("    -> [OK] Kiểm tra rò rỉ: Dữ liệu an toàn.")

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    raw_data_path = os.path.join(project_root, 'data', 'raw', 'customer_shopping_behavior.csv')
    processed_dir = os.path.join(project_root, 'data', 'processed')
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    # 1. Đọc và Tiền xử lý cơ bản
    df = pd.read_csv(raw_data_path)
    df = clean_data(df)
    df = add_time_features(df)
    
    # 2. Chia Train/Test (80-20) TRƯỚC KHI tạo Mappings để tránh Leakage
    print("Đang chia tách Train/Test (80-20)...")
    train_df, test_df, _, _ = train_test_split_custom(df, df, test_size=0.2, random_state=42)
    
    # 3. Tính toán Aggregate & Encode
    train_processed, test_processed, mappings = add_aggregate_features_and_encode(train_df, test_df)
    
    # 4. Tách X (Đặc trưng) và y (Mục tiêu)
    feature_cols = [
        'Age', 'Quantity', 'Discount (%)', 'Previous Purchases', 'Review Rating',
        'Month', 'Day', 'DayOfWeek', 
        'Gender_Encoded', 'Location_Encoded', 'Online/Offline_Encoded', 
        'Category_Encoded', 'Brand_Encoded', 'Subscription Status_Encoded', 'Frequency of Purchases_Encoded',
        'Location_Historical_Avg_Amount'
    ]
    target_col = 'Purchase Amount (₹)'
    
    assert_no_leakage(feature_cols)
    
    X_train = train_processed[feature_cols]
    X_test = test_processed[feature_cols]
    
    # Chuẩn hóa biến mục tiêu bằng Logarit để xử lý độ lệch phân phối
    y_train = np.log1p(train_processed[target_col])
    y_test = np.log1p(test_processed[target_col])
    
    # 5. Lưu ra đĩa
    print(f"[*] Đang lưu các ma trận và từ điển mappings vào {processed_dir}...")
    X_train.to_pickle(os.path.join(processed_dir, 'X_train.pkl'))
    X_test.to_pickle(os.path.join(processed_dir, 'X_test.pkl'))
    y_train.to_pickle(os.path.join(processed_dir, 'y_train.pkl'))
    y_test.to_pickle(os.path.join(processed_dir, 'y_test.pkl'))
    
    # Lưu từ điển để dùng cho Streamlit Web App sau này
    with open(os.path.join(processed_dir, 'mappings.pkl'), 'wb') as f:
        pickle.dump(mappings, f)
    
    print("\n ĐÃ HOÀN TẤT TIỀN XỬ LÝ NÂNG CAO!")
    print(f"    - Kích thước tập X_train: {X_train.shape}")
    print(f"    - Kích thước tập X_test:  {X_test.shape}")

if __name__ == "__main__":
    main()