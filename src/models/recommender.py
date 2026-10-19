import numpy as np
import pandas as pd

def get_recommendations(customer_id, df, top_n=5):
    """
    Gợi ý sản phẩm bằng EXPLICIT User-Based Collaborative Filtering.
    Sử dụng Review Rating (1-5 sao) để tính Cosine Similarity.
    """
    # 1. Kiểm tra khách hàng có tồn tại không
    if customer_id not in df['Customer ID'].unique():
        return None
        
    # 2. Tạo User-Item Matrix (Dùng Review Rating thay vì đếm số lần mua)
    # Nếu mua nhiều lần 1 món, lấy điểm Rate cao nhất (max)
    user_item = df.pivot_table(
        index='Customer ID', 
        columns='Item Purchased', 
        values='Review Rating', 
        aggfunc='max'
    ).fillna(0)
    
    # 3. Vector của khách hàng hiện tại
    target_user_vector = user_item.loc[customer_id].values
    
    # Lấy tập hợp các sản phẩm khách hàng mục tiêu ĐÃ MUA (Rate > 0)
    target_bought_items = set(user_item.columns[target_user_vector > 0])
    
    # 4. Tính Cosine Similarity bằng Toán học
    matrix_values = user_item.values
    dot_product = matrix_values.dot(target_user_vector)
    
    norm_matrix = np.linalg.norm(matrix_values, axis=1)
    norm_target = np.linalg.norm(target_user_vector)
    
    # Tránh lỗi chia cho 0
    norm_matrix[norm_matrix == 0] = 1e-9
    norm_target = norm_target if norm_target > 0 else 1e-9
    
    similarities = dot_product / (norm_matrix * norm_target)
    
    # 5. Tìm Top khách hàng giống "GU" nhất (Bỏ qua chính họ ở vị trí số 0)
    similar_users_idx = similarities.argsort()[::-1][1:11]
    
    # 6. Tìm sản phẩm khách hàng này chưa mua nhưng những người giống "Gu" đã mua và đánh giá cao
    recommended_items = {}
    
    for idx in similar_users_idx:
        similar_user_id = user_item.index[idx]
        similarity_score = similarities[idx]
        
        similar_user_vector = user_item.loc[similar_user_id].values
        
        # Chỉ xét các sản phẩm người kia đã mua
        for i, rating in enumerate(similar_user_vector):
            if rating > 0:
                item = user_item.columns[i]
                if item not in target_bought_items:
                    # Trọng số gợi ý = Độ giống nhau * Điểm đánh giá (1-5 sao)
                    recommended_items[item] = recommended_items.get(item, 0) + (similarity_score * rating)
                
    # 7. Trả về Top N sản phẩm có điểm gợi ý cao nhất
    sorted_items = sorted(recommended_items.items(), key=lambda x: x[1], reverse=True)
    return [item[0] for item in sorted_items[:top_n]]