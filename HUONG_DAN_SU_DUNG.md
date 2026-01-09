# Hướng dẫn Sử dụng Dự án Phân tích Titanic

## 📋 Tổng quan

Dự án này thực hiện phân tích toàn diện dữ liệu hành khách tàu Titanic để dự đoán khả năng sống sót. Đây là một dự án Data Science hoàn chỉnh từ A-Z, bao gồm tất cả các bước trong quy trình phân tích dữ liệu chuyên nghiệp.

## 🚀 Cách sử dụng nhanh

### Phương pháp 1: Chạy tự động (Khuyến nghị)

```bash
# Di chuyển vào thư mục dự án
cd titanic_analysis

# Cài đặt thư viện
pip install -r requirements.txt

# Chạy toàn bộ pipeline tự động
python run_analysis.py
```

### Phương pháp 2: Chạy từng bước với Jupyter Notebooks

```bash
# Khởi động Jupyter Notebook
jupyter notebook

# Chạy các notebook theo thứ tự:
# 1. notebooks/01_data_understanding.ipynb
# 2. notebooks/02_data_preprocessing.ipynb  
# 3. notebooks/03_exploratory_data_analysis.ipynb
# 4. notebooks/04_feature_selection.ipynb
# 5. notebooks/05_model_evaluation.ipynb
```

## 📁 Cấu trúc Dự án

```
titanic_analysis/
├── README.md                           # Mô tả tổng quan dự án
├── HUONG_DAN_SU_DUNG.md               # File này
├── requirements.txt                    # Danh sách thư viện cần thiết
├── run_analysis.py                     # Script chạy tự động toàn bộ pipeline
│
├── data/                               # Thư mục chứa dữ liệu
│   ├── titanic.csv                     # Dữ liệu gốc (cần tải về)
│   ├── titanic_processed.csv           # Dữ liệu đã tiền xử lý
│   ├── titanic_final.csv              # Dữ liệu cuối cùng cho mô hình
│   └── model_results.csv              # Kết quả so sánh mô hình
│
├── notebooks/                          # Jupyter notebooks cho từng bước
│   ├── 01_data_understanding.ipynb     # Thu thập và hiểu dữ liệu
│   ├── 02_data_preprocessing.ipynb     # Tiền xử lý và làm sạch dữ liệu
│   ├── 03_exploratory_data_analysis.ipynb  # Phân tích khám phá dữ liệu
│   ├── 04_feature_selection.ipynb      # Lựa chọn đặc trưng
│   └── 05_model_evaluation.ipynb       # Đánh giá mô hình
│
├── src/                                # Mã nguồn Python
│   ├── data_preprocessing.py           # Module tiền xử lý dữ liệu
│   └── model_evaluation.py             # Module đánh giá mô hình
│
├── models/                             # Thư mục lưu mô hình đã huấn luyện
├── visualizations/                     # Thư mục lưu biểu đồ và hình ảnh
└── .gitignore                         # File gitignore
```

## 📊 Dữ liệu

### Tải dữ liệu Titanic

Bạn có thể tải dữ liệu từ các nguồn sau:

1. **Kaggle** (Khuyến nghị): https://www.kaggle.com/c/titanic/data
2. **Seaborn**: Sử dụng `sns.load_dataset('titanic')`
3. **Dữ liệu mẫu**: Dự án sẽ tự động tạo dữ liệu mẫu nếu không tìm thấy file gốc

### Đặt file dữ liệu

Sau khi tải về, đặt file `titanic.csv` vào thư mục `data/`:

```
titanic_analysis/
└── data/
    └── titanic.csv  ← Đặt file ở đây
```

## 🔧 Cài đặt

### Yêu cầu hệ thống

- Python 3.7+
- Jupyter Notebook (tùy chọn)
- Các thư viện trong `requirements.txt`

### Cài đặt thư viện

```bash
# Sử dụng pip
pip install -r requirements.txt

# Hoặc sử dụng conda
conda install --file requirements.txt
```

### Thư viện chính được sử dụng

- **pandas**: Xử lý và phân tích dữ liệu
- **numpy**: Tính toán số học
- **matplotlib & seaborn**: Trực quan hóa dữ liệu
- **scikit-learn**: Machine learning
- **plotly**: Biểu đồ tương tác
- **jupyter**: Môi trường notebook

## 📈 Quy trình Phân tích

### Bước 1: Thu thập và Hiểu dữ liệu
- Đọc và khám phá cấu trúc dữ liệu
- Hiểu ý nghĩa từng cột
- Phân tích dữ liệu thiếu
- Thống kê mô tả ban đầu

### Bước 2: Tiền xử lý và Làm sạch dữ liệu
- Xử lý dữ liệu thiếu bằng thuật toán MICE
- Tạo đặc trưng mới (FamilySize, IsAlone, Title, etc.)
- Mã hóa biến phân loại (One-Hot Encoding)
- Loại bỏ dữ liệu trùng lặp

### Bước 3: Phân tích Khám phá Dữ liệu (EDA)
- Ma trận tương quan và heatmap
- Phân tích mối quan hệ với biến mục tiêu
- Trực quan hóa các yếu tố ảnh hưởng
- Rút ra insights quan trọng

### Bước 4: Lựa chọn Đặc trưng
- Random Forest Feature Importance
- Recursive Feature Elimination (RFE)
- Statistical F-tests (SelectKBest)
- Phát hiện outliers bằng Isolation Forest

### Bước 5: Đánh giá Mô hình
- Huấn luyện 6 mô hình khác nhau
- So sánh hiệu suất bằng nhiều metrics
- Vẽ đường cong ROC và tính AUC
- Cross-validation để đánh giá độ ổn định

## 🎯 Kết quả Mong đợi

Sau khi chạy xong, bạn sẽ có:

1. **Dữ liệu đã xử lý** sẵn sàng cho machine learning
2. **Insights quan trọng** về các yếu tố ảnh hưởng đến khả năng sống sót
3. **Mô hình dự đoán** với hiệu suất tối ưu
4. **Báo cáo chi tiết** về toàn bộ quá trình phân tích
5. **Visualizations** chuyên nghiệp và dễ hiểu

## 🔍 Các Insights Chính

Dự án sẽ giúp bạn khám phá:

- **Giới tính** là yếu tố quan trọng nhất (phụ nữ có tỷ lệ sống sót cao hơn)
- **Hạng vé** phản ánh địa vị xã hội và khả năng sống sót
- **Tuổi tác** ảnh hưởng (trẻ em được ưu tiên cứu hộ)
- **Kích thước gia đình** có tác động (gia đình vừa phải tốt nhất)
- **Vị trí cabin** liên quan đến khả năng thoát hiểm

## 🛠️ Tùy chỉnh và Mở rộng

### Thêm mô hình mới

Chỉnh sửa file `src/model_evaluation.py`, thêm mô hình vào hàm `get_models()`:

```python
def get_models():
    models = {
        # ... các mô hình hiện có
        'XGBoost': XGBClassifier(random_state=42),
        'LightGBM': LGBMClassifier(random_state=42)
    }
    return models
```

### Thêm đặc trưng mới

Chỉnh sửa file `src/data_preprocessing.py`, thêm vào hàm `create_features()`:

```python
def create_features(df):
    # ... code hiện có
    
    # Thêm đặc trưng mới
    df_new['NewFeature'] = # logic tạo đặc trưng
    
    return df_new
```

### Thay đổi tham số

Các tham số có thể điều chỉnh:
- Tỷ lệ train/test split
- Số folds cho cross-validation  
- Hyperparameters của các mô hình
- Ngưỡng phát hiện outliers

## ❓ Xử lý Sự cố

### Lỗi thường gặp

1. **ModuleNotFoundError**: Chưa cài đặt thư viện
   ```bash
   pip install -r requirements.txt
   ```

2. **FileNotFoundError**: Không tìm thấy dữ liệu
   - Đặt file `titanic.csv` vào thư mục `data/`
   - Hoặc để dự án tự tạo dữ liệu mẫu

3. **Memory Error**: Dữ liệu quá lớn
   - Giảm kích thước dữ liệu mẫu
   - Sử dụng máy có RAM cao hơn

### Liên hệ hỗ trợ

Nếu gặp vấn đề, bạn có thể:
- Kiểm tra log lỗi chi tiết
- Đọc documentation của các thư viện
- Tham khảo cộng đồng Stack Overflow

## 🎓 Học hỏi thêm

Dự án này áp dụng nhiều kỹ thuật Data Science quan trọng:

- **Data Preprocessing**: MICE imputation, feature engineering
- **Exploratory Data Analysis**: Statistical analysis, visualization
- **Feature Selection**: RFE, statistical tests, outlier detection
- **Machine Learning**: Multiple algorithms, model comparison
- **Model Evaluation**: ROC curves, cross-validation, comprehensive metrics

Đây là một dự án tuyệt vời để:
- Học quy trình Data Science hoàn chỉnh
- Thực hành các kỹ thuật phân tích dữ liệu
- Xây dựng portfolio chuyên nghiệp
- Chuẩn bị cho phỏng vấn Data Science

## 🎉 Chúc mừng!

Bạn đã hoàn thành một dự án Data Science chuyên nghiệp! Hãy chia sẻ kết quả và tiếp tục khám phá thế giới dữ liệu thú vị.