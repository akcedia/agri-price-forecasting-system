"""
Model training and data preparation logic.
"""
import pandas as pd
from xgboost import XGBRegressor

def prepare_data(df, target_col='price_avg', test_ratio=0.2):
    """
    Prepares features and performs a chronological train-test split.
    """
    # Veri sızıntısını (data leakage) önlemek için tarihe göre sıralıyoruz
    df = df.sort_values('date').copy()
    
    # Gelecek fiyatları tahmin edeceğimiz için min ve max fiyatları kullanmıyoruz
    # Sadece önceden hesapladığımız feature'ları kullanıyoruz.
    feature_cols = [
        'lag_1', 'lag_3', 'lag_7', 'rolling_mean_7', 
        'rolling_mean_30', 'rolling_std_7', 'month', 'day_of_week'
    ]
    
    # Kategorik verileri (market ve product) ML modelinin anlayacağı sayısal formata (One-Hot) çeviriyoruz
    df_encoded = pd.get_dummies(df[['market', 'product']], drop_first=True)
    
    # Özellikler (X) ve Hedef Değişken (y)
    X = pd.concat([df[feature_cols], df_encoded], axis=1)
    y = df[target_col]
    
    # Zamana dayalı (chronological) Train/Test Split
    split_idx = int(len(X) * (1 - test_ratio))
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Hangi feature'ların kullanıldığını kaydetmek için X.columns'u da dönüyoruz
    return X_train, X_test, y_train, y_test, X.columns

def train_model(X_train, y_train):
    """
    XGBoost modelini eğitir.
    """
    model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    return model
