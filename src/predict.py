"""
7-day forecast logic and decision support (SELL/HOLD).
"""
import pandas as pd
import numpy as np

def predict_future(model, df_history, feature_cols, days=7):
    """
    Simulates auto-regressive 7-day forecasting.
    df_history: Seçilen TEK bir ürünün geçmiş verisi (encoded sütunlar dahil).
    feature_cols: Modelin eğitildiği sütun isimleri (X.columns).
    """
    predictions = []
    history = df_history.copy().reset_index(drop=True)
    
    last_date = pd.to_datetime(history['date'].iloc[-1])
    
    for i in range(days):
        next_date = last_date + pd.Timedelta(days=1)
        
        # Yeni gün için lag ve rolling özelliklerini hesapla
        lag_1 = history['price_avg'].iloc[-1]
        lag_3 = history['price_avg'].iloc[-3] if len(history) >=3 else lag_1
        lag_7 = history['price_avg'].iloc[-7] if len(history) >=7 else lag_1
        
        rolling_mean_7 = history['price_avg'].iloc[-7:].mean()
        rolling_mean_30 = history['price_avg'].iloc[-30:].mean() if len(history) >=30 else history['price_avg'].mean()
        rolling_std_7 = history['price_avg'].iloc[-7:].std()
        if pd.isna(rolling_std_7): rolling_std_7 = 0
        
        new_row_data = {
            'date': next_date,
            'price_avg': np.nan,  # Bunu tahmin edeceğiz
            'lag_1': lag_1,
            'lag_3': lag_3,
            'lag_7': lag_7,
            'rolling_mean_7': rolling_mean_7,
            'rolling_mean_30': rolling_mean_30,
            'rolling_std_7': rolling_std_7,
            'month': next_date.month,
            'day_of_week': next_date.dayofweek
        }
        
        # Kategorik (One-Hot) sütunları geçmişteki son satırdan kopyala
        for col in feature_cols:
            if col not in new_row_data:
                new_row_data[col] = history[col].iloc[-1] if col in history.columns else 0
                
        # Modelin beklediği özellik formatına getir
        X_pred = pd.DataFrame([new_row_data])[feature_cols]
        
        # Tahmin et
        pred_price = model.predict(X_pred)[0]
        new_row_data['price_avg'] = pred_price
        
        # Bir sonraki döngü için tahmini geçmişe (history) ekle
        history = pd.concat([history, pd.DataFrame([new_row_data])], ignore_index=True)
        predictions.append({'date': next_date, 'predicted_price': pred_price})
        
        last_date = next_date
        
    return pd.DataFrame(predictions)

def decision_logic(predicted_price, current_price, threshold=0.0):
    """
    IF predicted_price > current_price + threshold -> HOLD
    ELSE -> SELL
    """
    if predicted_price > current_price + threshold:
        return "HOLD"
    else:
        return "SELL"
