import pandas as pd
import numpy as np
from src.models.linear_regression import LinearRegression

def forecast_next_7_days(df):
    """
    Dự báo tổng chi tiêu 7 ngày tới bằng thuật toán Tự hồi quy (Autoregressive - AR).
    Tái Sử dụng class LinearRegression.
    """
    # 1. Tính tổng chi tiêu theo ngày (CẬP NHẬT TÊN CỘT)
    df_daily = df.groupby(df['Purchase Date'].dt.date)['Purchase Amount (₹)'].sum().reset_index()
    df_daily['Purchase Date'] = pd.to_datetime(df_daily['Purchase Date'])
    df_daily = df_daily.sort_values('Purchase Date')
    
    y = df_daily['Purchase Amount (₹)'].values
    
    # 2. Tạo tập dữ liệu trượt (Sliding Window) với lag = 7
    window_size = 7
    X_train, y_train = [], []
    for i in range(window_size, len(y)):
        X_train.append(y[i-window_size : i])
        y_train.append(y[i])
        
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    # 3. Huấn luyện bằng mô hình Linear Regression tự code
    model = LinearRegression(fit_intercept=True)
    model.fit(X_train, y_train)
    
    # 4. Dự đoán đệ quy 7 ngày tới
    last_window = y[-window_size:]
    forecasts = []
    
    for _ in range(7):
        pred = model.predict(last_window.reshape(1, -1))[0]
        pred = max(0, pred)
        forecasts.append(pred)
        last_window = np.append(last_window[1:], pred)
        
    # 5. Định dạng kết quả
    last_date = df_daily['Purchase Date'].max()
    future_dates = [last_date + pd.Timedelta(days=i) for i in range(1, 8)]
    
    return pd.DataFrame({
        'Ngày': future_dates,
        'Dự báo Chi tiêu (₹)': forecasts # Đổi ký hiệu tiền tệ
    })