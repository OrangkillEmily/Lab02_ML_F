import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
    return directory

def load_data(filepath):
    return pd.read_csv(filepath)

def basic_clean_for_eda(df):
    """Làm sạch và chuẩn bị dữ liệu cho EDA"""
    df_clean = df.copy()
    # Chuyển đổi kiểu thời gian
    df_clean['Purchase Date'] = pd.to_datetime(df_clean['Purchase Date'])
    return df_clean

def print_outlier_analysis(df):
    print("="*20 + " PHÂN TÍCH OUTLIER (GIÁ TRỊ NGOẠI LAI) " + "="*20)
    print("\n1. BẢNG THỐNG KÊ MÔ TẢ (describe):")
    # Tập trung vào Số lượng và Số tiền
    num_cols = ['Quantity', 'Purchase Amount (₹)', 'Discount (%)', 'Review Rating']
    print(df[num_cols].describe().round(2))
    
    print("\n2. ĐO LƯỜNG GIỚI HẠN BẰNG BÁCH PHÂN VỊ (99%):")
    q99_qty = df['Quantity'].quantile(0.99)
    q99_amt = df['Purchase Amount (₹)'].quantile(0.99)
    print(f"- 99% đơn hàng có Số lượng từ {q99_qty:.2f} trở xuống.")
    print(f"- 99% đơn hàng có Giá trị từ ₹{q99_amt:.2f} trở xuống.")
    print("="*79)

def plot_outlier_boxplots(df, output_dir):
    print("Đang vẽ Biểu đồ Hộp (Boxplots) để nhận diện Outlier...")
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    sns.boxplot(x=df['Quantity'], color='skyblue')
    plt.title('Phân bố Số lượng (Quantity)')
    
    plt.subplot(1, 2, 2)
    sns.boxplot(x=df['Purchase Amount (₹)'], color='salmon')
    plt.title('Phân bố Doanh thu (Purchase Amount)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'outlier_boxplots.png'))
    plt.close()

def plot_correlation_heatmap(df, output_dir):
    print("Đang vẽ Ma trận tương quan (Correlation Heatmap)...")
    # Chọn các cột số học quan trọng của Dataset mới
    numeric_df = df[['Age', 'Quantity', 'Purchase Amount (₹)', 
                     'Discount (%)', 'Review Rating', 'Previous Purchases']]
    corr = numeric_df.corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Ma trận tương quan các biến số học', fontsize=14)
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()

def plot_top_selling_products(df, output_dir):
    print("Đang vẽ biểu đồ Top 10 sản phẩm bán chạy nhất...")
    # Tính theo danh mục Item Purchased thay vì StockCode/Description
    top_products = df.groupby('Item Purchased')['Quantity'].sum().sort_values(ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(top_products.index.astype(str), top_products.values)
    ax.invert_yaxis()
    ax.set_title('Top 10 Sản phẩm bán chạy nhất', fontsize=14)
    ax.set_xlabel('Tổng số lượng')
    ax.set_ylabel('Sản phẩm')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'top_products.png'), dpi=150)
    plt.close(fig)

def plot_timeseries_rolling_mean(df, output_dir):
    print("Đang vẽ phân tích chuỗi thời gian (Rolling Means)...")
    # Nhóm theo ngày
    daily_sales = df.groupby('Purchase Date')['Purchase Amount (₹)'].sum().reset_index()
    daily_sales = daily_sales.sort_values('Purchase Date').set_index('Purchase Date')
    
    daily_sales['7-day MA'] = daily_sales['Purchase Amount (₹)'].rolling(window=7).mean()
    daily_sales['30-day MA'] = daily_sales['Purchase Amount (₹)'].rolling(window=30).mean()
    
    plt.figure(figsize=(15, 6))
    plt.plot(daily_sales.index, daily_sales['Purchase Amount (₹)'], 
             label='Doanh thu theo ngày', color='lightgrey', alpha=0.6)
    plt.plot(daily_sales.index, daily_sales['7-day MA'], 
             label='Trung bình 7 ngày (Xu hướng tuần)', color='darkorange')
    plt.plot(daily_sales.index, daily_sales['30-day MA'], 
             label='Trung bình 30 ngày (Xu hướng tháng)', color='green')
    
    plt.title('Xu hướng doanh thu với Đường trung bình trượt (Rolling Means)', fontsize=14)
    plt.xlabel('Thời gian')
    plt.ylabel('Doanh thu (₹)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'timeseries_trends.png'))
    plt.close()

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    raw_path = os.path.join(project_root, "data", "raw", "customer_shopping_behavior.csv")
    output_dir = os.path.join(project_root, "docs", "images")
    ensure_dir(output_dir)
    df = basic_clean_for_eda(load_data(raw_path))
    print_outlier_analysis(df)
    plot_outlier_boxplots(df, output_dir)
    plot_correlation_heatmap(df, output_dir)
    plot_top_selling_products(df, output_dir)
    plot_timeseries_rolling_mean(df, output_dir)
    print(f"EDA figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
