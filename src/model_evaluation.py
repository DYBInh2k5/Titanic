"""
Module đánh giá mô hình cho dự án Titanic
Chứa các hàm tiện ích để huấn luyện và đánh giá mô hình
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

def get_models():
    """
    Trả về dictionary các mô hình machine learning
    
    Returns:
        dict: Dictionary chứa các mô hình
    """
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'Naive Bayes': GaussianNB(),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
    }
    return models

def train_and_evaluate_models(X, y, test_size=0.2, random_state=42):
    """
    Huấn luyện và đánh giá nhiều mô hình
    
    Args:
        X (pd.DataFrame): Đặc trưng
        y (pd.Series): Biến mục tiêu
        test_size (float): Tỷ lệ tập test
        random_state (int): Random seed
        
    Returns:
        tuple: (results_df, trained_models, X_test, y_test)
    """
    # Chia dữ liệu
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Chuẩn hóa dữ liệu
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = get_models()
    results = []
    trained_models = {}
    
    print("🔄 Đang huấn luyện các mô hình...")
    
    for name, model in models.items():
        print(f"   Huấn luyện {name}...")
        
        # Chọn dữ liệu phù hợp
        if name in ['Logistic Regression', 'SVM', 'K-Nearest Neighbors']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Tính metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'AUC': auc
        })
        
        trained_models[name] = {
            'model': model,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'scaler': scaler if name in ['Logistic Regression', 'SVM', 'K-Nearest Neighbors'] else None
        }
    
    results_df = pd.DataFrame(results).sort_values('AUC', ascending=False)
    print("✅ Hoàn thành huấn luyện")
    
    return results_df, trained_models, X_test, y_test

def plot_roc_curves(trained_models, y_test):
    """
    Vẽ đường cong ROC cho tất cả mô hình
    
    Args:
        trained_models (dict): Dictionary các mô hình đã huấn luyện
        y_test (pd.Series): Nhãn thực tế của tập test
    """
    plt.figure(figsize=(12, 8))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for i, (name, model_info) in enumerate(trained_models.items()):
        y_pred_proba = model_info['y_pred_proba']
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        plt.plot(fpr, tpr, color=colors[i], linewidth=2, 
                 label=f'{name} (AUC = {auc_score:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier (AUC = 0.500)')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Đường cong ROC - So sánh các Mô hình', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_confusion_matrix(y_true, y_pred, model_name):
    """
    Vẽ ma trận nhầm lẫn
    
    Args:
        y_true (array): Nhãn thực tế
        y_pred (array): Nhãn dự đoán
        model_name (str): Tên mô hình
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Không sống sót', 'Sống sót'],
                yticklabels=['Không sống sót', 'Sống sót'])
    plt.title(f'Ma trận Nhầm lẫn - {model_name}', fontsize=14)
    plt.xlabel('Dự đoán')
    plt.ylabel('Thực tế')
    plt.show()

def perform_cross_validation(model, X, y, cv_folds=5):
    """
    Thực hiện cross-validation
    
    Args:
        model: Mô hình đã huấn luyện
        X (pd.DataFrame): Đặc trưng
        y (pd.Series): Biến mục tiêu
        cv_folds (int): Số folds
        
    Returns:
        dict: Kết quả cross-validation
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    cv_accuracy = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    cv_precision = cross_val_score(model, X, y, cv=cv, scoring='precision')
    cv_recall = cross_val_score(model, X, y, cv=cv, scoring='recall')
    cv_f1 = cross_val_score(model, X, y, cv=cv, scoring='f1')
    cv_auc = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    
    results = {
        'accuracy': cv_accuracy,
        'precision': cv_precision,
        'recall': cv_recall,
        'f1': cv_f1,
        'auc': cv_auc
    }
    
    return results

def generate_model_report(results_df, best_model_name, cv_results=None):
    """
    Tạo báo cáo tổng kết mô hình
    
    Args:
        results_df (pd.DataFrame): Kết quả so sánh mô hình
        best_model_name (str): Tên mô hình tốt nhất
        cv_results (dict): Kết quả cross-validation
    """
    print("🎯 BÁO CÁO TỔNG KẾT MÔ HÌNH")
    print("=" * 50)
    
    print(f"\n🏆 Mô hình tốt nhất: {best_model_name}")
    best_results = results_df[results_df['Model'] == best_model_name].iloc[0]
    
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']:
        print(f"   {metric}: {best_results[metric]:.4f}")
    
    if cv_results:
        print(f"\n📈 Cross-Validation (AUC):")
        print(f"   Trung bình: {cv_results['auc'].mean():.4f}")
        print(f"   Độ lệch chuẩn: {cv_results['auc'].std():.4f}")
    
    # Đánh giá hiệu suất
    auc_score = best_results['AUC']
    if auc_score >= 0.9:
        rating = "XUẤT SẮC 🌟"
    elif auc_score >= 0.8:
        rating = "TỐT ⭐"
    elif auc_score >= 0.7:
        rating = "KHẤP NHẬN ĐƯỢC 👍"
    else:
        rating = "CẦN CẢI THIỆN ⚠️"
    
    print(f"\n🎯 Đánh giá tổng thể: {rating}")
    print("=" * 50)