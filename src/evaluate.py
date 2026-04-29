"""
Calculate MAE, RMSE.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_model(model, X_test, y_test):
    """
    Modelin tahmin gücünü test seti üzerinde ölçer (MAE ve RMSE hesaplar).
    """
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    
    return {
        'MAE': mae,
        'RMSE': rmse
    }
