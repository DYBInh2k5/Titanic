"""
Module xử lý dữ liệu cho dự án Titanic
Chứa các hàm tiện ích để tiền xử lý dữ liệu
"""

import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_titanic_data(file_path):
    """
    Đọc dữ liệu Titanic từ file CSV
    
    Args:
        file_path (str): Đường dẫn đến file CSV
        
    Returns:
        pd.DataFrame: DataFrame chứa dữ liệu Titanic
    """
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Đã đọc dữ liệu thành công: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"❌ Không tìm thấy file: {file_path}")
        return None

def create_features(df):
    """
    Tạo các đặc trưng mới từ dữ liệu gốc
    
    Args:
        df (pd.DataFrame): DataFrame gốc
        
    Returns:
        pd.DataFrame: DataFrame với các đặc trưng mới
    """
    df_new = df.copy()
    
    # Tạo FamilySize
    df_new['FamilySize'] = df_new['SibSp'] + df_new['Parch'] + 1
    
    # Tạo IsAlone
    df_new['IsAlone'] = (df_new['FamilySize'] == 1).astype(int)
    
    # Trích xuất Title từ Name
    df_new['Title'] = df_new['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Nhóm các title hiếm gặp
    title_counts = df_new['Title'].value_counts()
    rare_titles = title_counts[title_counts < 10].index
    df_new['Title'] = df_new['Title'].replace(rare_titles, 'Rare')
    
    # Tạo AgeGroup
    def categorize_age(age):
        if pd.isna(age):
            return 'Unknown'
        elif age < 12:
            return 'Child'
        elif age < 18:
            return 'Teenager'
        elif age < 60:
            return 'Adult'
        else:
            return 'Senior'
    
    df_new['AgeGroup'] = df_new['Age'].apply(categorize_age)
    
    # Tạo HasCabin
    df_new['HasCabin'] = df_new['Cabin'].notna().astype(int)
    
    print("✅ Đã tạo các đặc trưng mới")
    return df_new

def handle_missing_values(df):
    """
    Xử lý dữ liệu thiếu
    
    Args:
        df (pd.DataFrame): DataFrame có dữ liệu thiếu
        
    Returns:
        pd.DataFrame: DataFrame đã xử lý dữ liệu thiếu
    """
    df_processed = df.copy()
    
    # Xử lý Embarked
    embarked_mode = df_processed['Embarked'].mode()[0]
    df_processed['Embarked'].fillna(embarked_mode, inplace=True)
    
    # Xử lý Age bằng MICE
    numeric_cols = ['Pclass', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'IsAlone', 'HasCabin']
    age_impute_data = df_processed[numeric_cols + ['Age']].copy()
    
    mice_imputer = IterativeImputer(random_state=42, max_iter=10)
    age_imputed = mice_imputer.fit_transform(age_impute_data)
    df_processed['Age'] = age_imputed[:, -1]
    
    print("✅ Đã xử lý dữ liệu thiếu")
    return df_processed

def encode_categorical_features(df):
    """
    Mã hóa các biến phân loại
    
    Args:
        df (pd.DataFrame): DataFrame với biến phân loại
        
    Returns:
        pd.DataFrame: DataFrame đã mã hóa
    """
    df_encoded = df.copy()
    
    # One-Hot Encoding
    categorical_cols = ['Sex', 'Embarked', 'Title', 'AgeGroup']
    df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, 
                               prefix=categorical_cols, drop_first=True)
    
    print("✅ Đã mã hóa biến phân loại")
    return df_encoded

def preprocess_titanic_data(file_path, save_path=None):
    """
    Pipeline hoàn chỉnh để tiền xử lý dữ liệu Titanic
    
    Args:
        file_path (str): Đường dẫn file dữ liệu gốc
        save_path (str): Đường dẫn lưu dữ liệu đã xử lý
        
    Returns:
        pd.DataFrame: DataFrame đã tiền xử lý
    """
    # Đọc dữ liệu
    df = load_titanic_data(file_path)
    if df is None:
        return None
    
    # Tạo đặc trưng mới
    df = create_features(df)
    
    # Xử lý dữ liệu thiếu
    df = handle_missing_values(df)
    
    # Mã hóa biến phân loại
    df = encode_categorical_features(df)
    
    # Loại bỏ các cột không cần thiết
    cols_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df = df.drop(columns=cols_to_drop, errors='ignore')
    
    # Lưu file nếu có đường dẫn
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"💾 Đã lưu dữ liệu đã xử lý: {save_path}")
    
    return df