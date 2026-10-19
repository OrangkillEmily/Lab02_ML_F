import os
import pickle
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime
from abc import ABC, abstractmethod
from src.predict import prepare_features
from src.models.arima import forecast_next_7_days
from src.models.recommender import get_recommendations

class Info(ABC):
    @abstractmethod
    def get_title(self):
        raise NotImplementedError

    @abstractmethod
    def get_message(self):
        raise NotImplementedError

    def render(self):
        return f"**{self.get_title()}**\n\n{self.get_message()}"

class ExpenditurePredictionInfo(Info):
    def __init__(self, location, hist_amt, order_date, model_choice, predicted_amt):
        self.location = location
        self.hist_amt = hist_amt
        self.order_date = order_date
        self.model_choice = model_choice
        self.predicted_amt = predicted_amt

    def get_title(self):
        return "🧠 Giải thích thuật toán"
    
    def get_message(self):
        weekday_names = ["Chủ Nhật", "Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy"]
        weekday_label = weekday_names[self.order_date.weekday()]
        return (
            f"Mô hình nhận thấy khu vực **{self.location}** trong quá khứ thường chi tiêu trung bình khoảng "
            f"**₹{self.hist_amt:,.2f}** mỗi đơn. "
            f"Kết hợp với yếu tố thời gian là **{weekday_label}**, cùng các thông tin nhân khẩu học và hệ số định giá thương hiệu, "
            f"thuật toán **{self.model_choice}** dự phóng mức chi tiêu sẽ là **₹{self.predicted_amt:,.2f}**."
        )

# --- CÁC HÀM CACHE DỮ LIỆU ---
@st.cache_data
def load_mappings(filepath):
    with open(filepath, 'rb') as f: return pickle.load(f)

@st.cache_resource
def load_model(filepath):
    with open(filepath, 'rb') as f: return pickle.load(f)

@st.cache_data
def load_raw_dataset(filepath):
    """Tải và làm sạch dữ liệu gốc phục vụ Tab 2 và 3"""
    df = pd.read_csv(filepath)
    # Làm sạch tương tự preprocess.py
    df['Online Store'] = df['Online Store'].fillna('Offline/In-Store')
    df['Festival/Sale'] = df['Festival/Sale'].fillna('Standard Day')
    df['Delivery Speed'] = df['Delivery Speed'].fillna('Not Applicable')
    df['Size'] = df['Size'].fillna('Standard/Free Size')
    df['Purchase Date'] = pd.to_datetime(df['Purchase Date'])
    return df

# --- GIAO DIỆN CHÍNH ---
def main():
    st.set_page_config(page_title="Hệ Sinh Thái Bán Lẻ AI", page_icon="🛍️", layout="wide")
    
    # Đường dẫn (Cập nhật tên dataset mới)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    mappings_path = os.path.join(current_dir, 'data', 'processed', 'mappings.pkl')
    raw_data_path = os.path.join(current_dir, 'data', 'raw', 'customer_shopping_behavior.csv')
    models_dir = os.path.join(current_dir, 'models')
    
    if not os.path.exists(mappings_path):
        st.error("⚠️ Hãy chạy Pipeline tiền xử lý trước để tạo file mappings.pkl!")
        return
        
    mappings = load_mappings(mappings_path)
    df_raw = load_raw_dataset(raw_data_path)
    
    st.title("🛍️ Hệ Sinh Thái AI: Dự Báo & Gợi Ý Bán Lẻ")
    st.markdown("Hệ thống tích hợp 3 tính năng cốt lõi được xây dựng hoàn toàn từ các thuật toán Toán học (From Scratch).")
    
    # TẠO 3 TABS
    tab1, tab2, tab3 = st.tabs(["🛒 Tab 1: Dự báo Chi tiêu (Regression)", 
                                "📈 Tab 2: Dự báo 7 ngày tới (Time Series)", 
                                "🎯 Tab 3: Gợi ý Sản phẩm (Recommender)"])
    
    with tab1:
        st.sidebar.header("⚙️ Cấu hình Tab 1")
        # Đưa XGBoost lên làm mặc định vì nó có R2 cao nhất (62%)
        model_choice = st.sidebar.selectbox("Chọn thuật toán dự đoán:", 
                                            ("XGBoost", "Random_Forest", "Decision_Tree", "Linear_Regression"))
        model_path = os.path.join(models_dir, f"{model_choice.lower()}.pkl")
        
        if os.path.exists(model_path):
            model = load_model(model_path)
            
            st.subheader("🛒 Nhập thông tin khách hàng & giao dịch")
            
            # Chia làm 3 cột cho giao diện thanh thoát hơn
            col1, col2, col3 = st.columns(3)
            with col1: 
                order_date = st.date_input("Ngày giao dịch:", datetime.today())
                location = st.selectbox("Khu vực (Location):", list(mappings['Location_encode'].keys()))
            with col2:
                age = st.number_input("Tuổi khách hàng:", min_value=12, max_value=100, value=30, step=1)
                gender = st.selectbox("Giới tính (Gender):", list(mappings['Gender_encode'].keys()))
            with col3:
                category = st.selectbox("Danh mục (Category):", list(mappings['Category_encode'].keys()))
                brand = st.selectbox("Thương hiệu (Brand):", list(mappings['Brand_encode'].keys()))

            if st.button("🚀 DỰ BÁO CHI TIÊU", type="primary"):
                # Gọi hàm prepare_features với 6 tham số mới
                X_input, hist_amt = prepare_features(order_date, location, age, gender, category, brand, mappings)
                
                # CHÚ Ý: Giải mã Logarit bằng np.expm1
                prediction_log = model.predict(X_input)[0]
                prediction = max(0, np.expm1(prediction_log))
                
                rc1, rc2, rc3 = st.columns(3)
                rc1.metric("Chi tiêu Dự kiến", f"₹{prediction:,.2f}")
                rc2.metric("Trung bình Khu vực", f"₹{hist_amt:,.2f} / đơn hàng")
                rc3.metric("Mô hình xử lý", model_choice)
                
                st.info(ExpenditurePredictionInfo(location, hist_amt, order_date, model_choice, prediction).render())
        else:
            st.warning(f"Chưa huấn luyện mô hình {model_choice}. Vui lòng chạy luồng huấn luyện trước.")

    
    with tab2:
        st.subheader("📈 Dự báo Tổng chi tiêu Hệ thống trong 7 Ngày Tới")
        st.markdown("Sử dụng mô hình **Tự hồi quy (Autoregressive)** với thuật toán Linear Regression tự xây dựng để dự đoán tương lai dựa trên độ trễ (lag=7) của quá khứ.")
        
        if st.button("📊 BẮT ĐẦU DỰ BÁO 7 NGÀY"):
            with st.spinner("Đang tính toán chuỗi thời gian..."):
                forecast_df = forecast_next_7_days(df_raw)
                
                col_chart, col_data = st.columns([2, 1])
                with col_chart:
                    # Chuyển đổi để vẽ biểu đồ line chart của Streamlit
                    chart_data = forecast_df.set_index('Ngày')
                    st.line_chart(chart_data, color="#f58518")
                
                with col_data:
                    # Hiển thị bảng với ký hiệu Rupee (₹)
                    st.dataframe(forecast_df.style.format({'Dự báo Chi tiêu (₹)': "₹{:,.2f}"}), use_container_width=True)

    
    with tab3:
        st.subheader("🎯 Hệ thống Gợi ý Sản phẩm (Explicit Collaborative Filtering)")
        st.markdown("Thuật toán **Đại số Tuyến tính (Cosine Similarity)** phân tích dựa trên *Đánh giá sao (Review Rating)* để tìm ra 5 sản phẩm mà khách hàng này có khả năng sẽ yêu thích nhất.")
        
        # ID giờ là CHUỖI (String), không phải Số nguyên nữa
        sample_ids = df_raw['Customer ID'].dropna().unique()[:5]
        st.caption(f"💡 Ví dụ một vài Mã khách hàng hợp lệ: **{', '.join(sample_ids)}**")
        
        # Chuyển từ number_input sang text_input
        cust_id_input = st.text_input("Nhập Mã Khách hàng (Customer ID):", value=sample_ids[0])
        
        if st.button("🎁 TÌM SẢN PHẨM GỢI Ý"):
            with st.spinner("Đang phân tích ma trận đánh giá (User-Item Matrix)..."):
                recs = get_recommendations(cust_id_input, df_raw, top_n=5)
                
                if recs is None:
                    st.error("❌ Không tìm thấy mã khách hàng này trong hệ thống!")
                elif not recs:
                    st.warning("⚠️ Khách hàng này đã mua và đánh giá hầu hết các sản phẩm, chưa có gợi ý mới.")
                else:
                    st.success(f"Khách hàng **{cust_id_input}** có thể sẽ thích 5 sản phẩm sau:")
                    for i, item in enumerate(recs, 1):
                        st.markdown(f"**{i}.** {item}")

if __name__ == '__main__':
    main()