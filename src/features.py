"""
Feature engineering: lags, rolling stats, seasonality.
"""
import pandas as pd

def create_features(df):
    """
    Generate time series features like lags and rolling statistics.
    Assumes df is already in standard schema and contains multiple products.
    """
    # Sort values by date to ensure proper time series operations
    df = df.sort_values(by=['market', 'product', 'date']).copy()
    
    # Feature engineering must be done grouped by market and product
    grouped = df.groupby(['market', 'product'])
    
    # Lags (Previous days' prices)
    df['lag_1'] = grouped['price_avg'].shift(1)
    df['lag_3'] = grouped['price_avg'].shift(3)
    df['lag_7'] = grouped['price_avg'].shift(7)
    
    # Rolling Means (Trend over time)
    df['rolling_mean_7'] = grouped['price_avg'].transform(lambda x: x.rolling(window=7, min_periods=1).mean())
    df['rolling_mean_30'] = grouped['price_avg'].transform(lambda x: x.rolling(window=30, min_periods=1).mean())
    
    # Rolling Standard Deviation (Volatility)
    df['rolling_std_7'] = grouped['price_avg'].transform(lambda x: x.rolling(window=7, min_periods=1).std())
    df['rolling_std_7'] = df['rolling_std_7'].fillna(0)
    
    # Time based features (Seasonality)
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    
    # Küçük datasetlerde lag işlemleri çok fazla NaN satır oluşturup
    # tüm datasetin silinmesine yol açabiliyor. Bu yüzden boşlukları mevcut fiyatla dolduruyoruz.
    df['lag_1'] = df['lag_1'].fillna(df['price_avg'])
    df['lag_3'] = df['lag_3'].fillna(df['price_avg'])
    df['lag_7'] = df['lag_7'].fillna(df['price_avg'])
    
    df['rolling_mean_7'] = df['rolling_mean_7'].fillna(df['price_avg'])
    df['rolling_mean_30'] = df['rolling_mean_30'].fillna(df['price_avg'])
    
    df = df.dropna().reset_index(drop=True)
    
    return df
