"""
Convert different datasets into the standard schema:
date, market, product, price_min, price_max, price_avg, currency, unit, source
"""
import pandas as pd

def standardize_public_dataset(df):
    """
    Standardize the sample public dataset.
    Expected columns: SN, Commodity, Date, Unit, Minimum, Maximum, Average
    """
    std_df = df.copy()
    
    rename_mapping = {
        'Date': 'date',
        'Commodity': 'product',
        'Minimum': 'price_min',
        'Maximum': 'price_max',
        'Average': 'price_avg',
        'Unit': 'unit'
    }
    std_df = std_df.rename(columns=rename_mapping)
    
    std_df['date'] = pd.to_datetime(std_df['date'], errors='coerce')
    
    std_df['market'] = 'Default_Market'
    std_df['currency'] = 'Unknown'
    std_df['source'] = 'Public_CSV'
    
    standard_columns = [
        'date', 'market', 'product', 'price_min', 'price_max', 'price_avg', 
        'currency', 'unit', 'source'
    ]
    
    std_df = std_df.dropna(subset=['date', 'product'])
    
    return std_df[standard_columns]

def standardize_custom_dataset(df, mapping):
    """
    Standardize ANY uploaded dataset based on user mapping.
    mapping is a dict: {'date': 'User_Date_Col', 'product': 'User_Product_Col', 'price_avg': 'User_Price_Col'}
    """
    std_df = df.copy()
    
    # Sütun isimlerini zorunlu şemamıza çeviriyoruz
    std_df = std_df.rename(columns={
        mapping['date']: 'date',
        mapping['product']: 'product',
        mapping['price_avg']: 'price_avg'
    })
    
    std_df['date'] = pd.to_datetime(std_df['date'], errors='coerce')
    
    # Eksik olan zorunlu sütunları varsayılan verilerle doldur
    std_df['market'] = 'Custom_Market'
    std_df['currency'] = 'Unknown'
    std_df['source'] = 'User_Upload'
    std_df['unit'] = 'Kg' # Varsayılan
    
    # Modelin ileride patlamaması için price_min ve price_max'i avg ile aynı yapıyoruz
    if 'price_min' not in std_df.columns:
        std_df['price_min'] = std_df['price_avg']
    if 'price_max' not in std_df.columns:
        std_df['price_max'] = std_df['price_avg']
        
    standard_columns = [
        'date', 'market', 'product', 'price_min', 'price_max', 'price_avg', 
        'currency', 'unit', 'source'
    ]
    
    # Tarih, ürün veya fiyatı olmayan bozuk satırları temizle
    std_df = std_df.dropna(subset=['date', 'product', 'price_avg'])
    
    return std_df[standard_columns]

def standardize_data(df, source_type='public', mapping=None):
    """
    Main adapter function to route to the correct standardization logic.
    """
    if source_type == 'public':
        return standardize_public_dataset(df)
    elif source_type == 'custom':
        return standardize_custom_dataset(df, mapping)
    else:
        raise ValueError(f"Unknown source_type: {source_type}")

