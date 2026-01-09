"""
Script chính để chạy toàn bộ pipeline phân tích Titanic
Sử dụng script này để chạy tự động toàn bộ quá trình phân tích
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Thêm thư mục src vào path
sys.path.append('src')

from data_preprocessing import preprocess_titanic_data
from model_evaluation import train_and_evaluate_models, plot_roc_curves, generate_model_report

def create_sample_data():
    """
    Tạo dữ liệu mẫu nếu không có file titanic.csv
    """
    print("📊 Tạo dữ liệu mẫu...")
    np.random.seed(42)
    n_samples = 891
    
    df = pd.DataFrame({
        'PassengerId': range(1, n_samples + 1),
        'Survived': np.random.choice([0, 1], n_samples, p=[0.62, 0.38]),
        'Pclass': np.random.choice([1, 2, 3], n_samples, p=[0.24, 0.21, 0.55]),
        'Name': [f'Sample Name {i}' for i in range(1, n_samples + 1)],
        'Sex': np.random.choice(['male', 'female'], n_samples, p=[0.65, 0.35]),
        'Age': np.random.normal(29, 14, n_samples),
        'SibSp': np.random.choice(range(6), n_samples, p=[0.68, 0.23, 0.06, 0.02, 0.01, 0.001]),
        'Parch': np.random.choice(range(7), n_samples, p=[0.76, 0.13, 0.08, 0.02, 0.004, 0.002, 0.001]),
        'Ticket': [f'TICKET{i}' for i in range(1, n_samples + 1)],
        'Fare': np.random.lognormal(2.5, 1.2, n_samples),
        'Cabin': [None if np.random.random() > 0.23 else f'C{i}' for i in range(1, n_samples + 1)],
        'Embarked': np.random.choice(['S', 'C', 'Q'], n_samples, p=[0.72, 0.19, 0.09])
    })
    
    # Tạo một số giá trị thiếu
    missing_age_indices = np.random.choice(df.index, 177, replace=False)
    df.loc[missing_age_indices, 'Age'] = np.nan
    
    missing_embarked_indices = np.random.choice(df.index, 2, replace=False)
    df.loc[missing_embarked_indices, 'Embarked'] = np.nan
    
    return df

def main():
    """
    Hàm chính để chạy toàn bộ pipeline
    """
    print("🚢 BẮT ĐẦU DỰ ÁN PHÂN TÍCH TITANIC")
    print("=" * 50)
    
    # Tạo thư mục data nếu chưa có
    os.makedirs('data', exist_ok=True)
    
    # Kiểm tra và tạo dữ liệu
    data_file = 'data/titanic.csv'
    if not os.path.exists(data_file):
        print(f"❌ Không tìm thấy {data_file}")
        print("📊 Tạo dữ liệu mẫu để demo...")
        sample_data = create_sample_data()
        sample_data.to_csv(data_file, index=False)
        print(f"✅ Đã tạo dữ liệu mẫu: {data_file}")
    
    # Bước 1: Tiền xử lý dữ liệu
    print("\n🔄 BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU")
    print("-" * 30)
    
    processed_data = preprocess_titanic_data(
        file_path=data_file,
        save_path='data/titanic_processed.csv'
    )
    
    if processed_data is None:
        print("❌ Lỗi trong quá trình tiền xử lý dữ liệu")
        return
    
    print(f"✅ Hoàn thành tiền xử lý: {processed_data.shape}")
    
    # Bước 2: Chuẩn bị dữ liệu cho mô hình
    print("\n🎯 BƯỚC 2: CHUẨN BỊ DỮ LIỆU CHO MÔ HÌNH")
    print("-" * 40)
    
    X = processed_data.drop('Survived', axis=1)
    y = processed_data['Survived']
    
    print(f"📊 Số đặc trưng: {X.shape[1]}")
    print(f"📊 Số mẫu: {X.shape[0]}")
    print(f"🎯 Tỷ lệ sống sót: {y.mean():.1%}")
    
    # Bước 3: Huấn luyện và đánh giá mô hình
    print("\n🤖 BƯỚC 3: HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH")
    print("-" * 45)
    
    results_df, trained_models, X_test, y_test = train_and_evaluate_models(X, y)
    
    print("\n📊 KẾT QUẢ SO SÁNH CÁC MÔ HÌNH:")
    print(results_df.round(4))
    
    # Tìm mô hình tốt nhất
    best_model_name = results_df.iloc[0]['Model']
    best_model_info = trained_models[best_model_name]
    
    print(f"\n🏆 Mô hình tốt nhất: {best_model_name}")
    
    # Bước 4: Vẽ đường cong ROC
    print("\n📈 BƯỚC 4: VẼ ĐƯỜNG CONG ROC")
    print("-" * 30)
    
    plot_roc_curves(trained_models, y_test)
    
    # Bước 5: Báo cáo tổng kết
    print("\n📋 BƯỚC 5: BÁO CÁO TỔNG KẾT")
    print("-" * 30)
    
    generate_model_report(results_df, best_model_name)
    
    # Lưu kết quả
    results_df.to_csv('data/model_results.csv', index=False)
    print(f"\n💾 Đã lưu kết quả: data/model_results.csv")
    
    print("\n🎉 HOÀN THÀNH DỰ ÁN!")
    print("=" * 50)
    
    return results_df, trained_models

if __name__ == "__main__":
    results, models = main()