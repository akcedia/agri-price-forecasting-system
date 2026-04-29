"""
Load raw datasets.
"""
import pandas as pd
import os

def load_file(filepath):
    """Loads a CSV or Excel file from the given filepath into a pandas DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filepath.endswith(('.xls', '.xlsx')):
        return pd.read_excel(filepath)
    else:
        raise ValueError("Unsupported file format. Please upload a CSV or Excel file.")

