"""
Streamlit UI.
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# Add project root to sys path so we can import from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_file
from src.adapters import standardize_data
from src.features import create_features
from src.model import prepare_data, train_model
from src.evaluate import evaluate_model
from src.predict import predict_future, decision_logic

st.set_page_config(page_title="Agri Price Forecasting", layout="wide")

st.title("🌾 Agri Price Forecasting & Decision Support System")
st.markdown("A modular ML system predicting agricultural prices and generating **SELL/HOLD** signals.")

# --- SIDEBAR ---
st.sidebar.header("1. Data Source")
uploaded_file = st.sidebar.file_uploader("Upload local dataset (CSV / Excel)", type=["csv", "xlsx", "xls"])

st.sidebar.header("2. Formatting & Settings")
currency_symbol = st.sidebar.selectbox("Select Currency Symbol", ["₺", "$", "€", "£", "NPR", ""])
target_margin_pct = st.sidebar.slider("Kar Beklentisi (Hold Threshold %)", min_value=0.0, max_value=20.0, value=2.0, step=0.5, help="Ürünü elde tutmak (HOLD) için beklediğiniz minimum kar yüzdesi.")

@st.cache_data
def load_raw_data(file_or_path):
    if isinstance(file_or_path, str):
        df_raw = load_file(file_or_path)
    else:
        # UploadedFile stream
        if file_or_path.name.endswith('.csv'):
            df_raw = pd.read_csv(file_or_path)
        else:
            df_raw = pd.read_excel(file_or_path)
    return df_raw

if not uploaded_file:
    st.info("👋 Hoş geldiniz! Analize başlamak için lütfen sol menüden bir veri seti (CSV veya Excel) yükleyin.")
    st.stop()

try:
    with st.spinner("Reading file..."):
        df_raw = load_raw_data(uploaded_file)
except Exception as e:
    st.sidebar.error(f"Error reading file: {e}")
    st.stop()

# --- DYNAMIC COLUMN MAPPING ---
# Check if this is the default dataset by looking at its columns
is_default = all(col in df_raw.columns for col in ['Date', 'Commodity', 'Average'])

if not is_default:
    st.sidebar.header("3. Map Your Columns")
    st.sidebar.info("Yeni bir veri yüklediniz. Lütfen modelin çalışabilmesi için sütunlarınızı eşleştirin.")
    
    cols = df_raw.columns.tolist()
    
    # Try to auto-guess the default selected columns
    guess_date = next((c for c in cols if 'date' in c.lower() or 'tarih' in c.lower()), cols[0])
    guess_product = next((c for c in cols if 'product' in c.lower() or 'ürün' in c.lower() or 'commodity' in c.lower() or 'item' in c.lower()), cols[0])
    guess_price = next((c for c in cols if 'price' in c.lower() or 'fiyat' in c.lower() or 'avg' in c.lower() or 'ortalama' in c.lower()), cols[0])
    
    date_col = st.sidebar.selectbox("Tarih Sütunu (Date)", cols, index=cols.index(guess_date))
    product_col = st.sidebar.selectbox("Ürün Sütunu (Product)", cols, index=cols.index(guess_product))
    price_col = st.sidebar.selectbox("Ortalama Fiyat (Price)", cols, index=cols.index(guess_price))
    
    mapping = {'date': date_col, 'product': product_col, 'price_avg': price_col}
    
    try:
        with st.spinner("Standardizing and generating features..."):
            df_std = standardize_data(df_raw, source_type='custom', mapping=mapping)
            df_feat = create_features(df_std)
        st.sidebar.success("Sütunlar eşleştirildi ve veri hazırlandı!")
    except Exception as e:
        st.error(f"Eşleştirme sırasında bir hata oluştu: {e}")
        st.stop()
else:
    with st.spinner("Standardizing and generating features..."):
        df_std = standardize_data(df_raw, source_type='public')
        df_feat = create_features(df_std)
    st.sidebar.success("Data successfully loaded & standardized!")

# --- PRODUCT SELECTION ---
st.sidebar.header("4. Forecast Configuration")
products = sorted(df_feat['product'].unique())
selected_product = st.sidebar.selectbox("Select Product", products)

# --- PIPELINE EXECUTION ---
st.write("---")

if len(df_feat) == 0:
    st.error("🚨 Veri seti hazırlık aşamasından sonra tamamen boşaldı! Lütfen verinizde eksik fiyatlar veya hatalı tarih formatı olmadığından emin olun.")
    st.stop()

st.header(f"Dashboard for: **{selected_product}**")

with st.spinner("Training model and forecasting..."):
    # Model pipeline
    X_train, X_test, y_train, y_test, feature_cols = prepare_data(df_feat)
    model = train_model(X_train, y_train)
    eval_metrics = evaluate_model(model, X_test, y_test)
    
    df_product = df_feat[df_feat['product'] == selected_product].sort_values('date').copy()
    
    if len(df_product) < 30:
        st.warning("⚠️ Uyarı: Bu ürün için 30'dan az veri var (Aylık/Özet veri olabilir). Günlük zaman serisi olmadığı için tahminler yüksek sapma gösterebilir.")
        
    # Her durumda tahmin yapmaya çalış (Forecast)
    forecast_df = predict_future(model, df_product, feature_cols, days=7)
    
    current_price = df_product['price_avg'].iloc[-1]
    predicted_avg_7days = forecast_df['predicted_price'].mean()
    
    threshold_value = (target_margin_pct / 100.0) * current_price 
    decision = decision_logic(predicted_avg_7days, current_price, threshold=threshold_value)
    
    # --- LAYOUT: MATCHING USER DRAWING ---
    col_left, col_right = st.columns([1, 2], gap="large")
    
    with col_left:
        st.subheader("Model Performance")
        st.info(f"""
        **MAE (Mean Absolute Error):** Modelin tahminlerinin gerçek fiyattan ortalama kaç birim ({currency_symbol}) saptığını gösterir.
        
        **RMSE (Root Mean Square Error):** Büyük sapmaları daha çok cezalandıran hata metridir. Yeni eklediğimiz grafikteki gölgeli **Güven Aralığını (Confidence Interval)** çizerken bu değeri kullandık.
        """)
        st.markdown(f"**MAE:** `{currency_symbol}{eval_metrics['MAE']:.2f}`")
        st.markdown(f"**RMSE:** `{currency_symbol}{eval_metrics['RMSE']:.2f}`")
        
        st.write("---")
        st.subheader("💡 AI Decision Signal")
        st.metric("Current Price", f"{currency_symbol}{current_price:.2f}")
        st.metric("Predicted 7-Day Avg", f"{currency_symbol}{predicted_avg_7days:.2f}")
        
        if decision == "HOLD":
            st.metric("Action", "🛑 HOLD", f"Beklenen Kar > %{target_margin_pct:.1f}")
        else:
            st.metric("Action", "✅ SELL", f"Beklenen Kar < %{target_margin_pct:.1f}")
            
    with col_right:
        st.subheader("📈 Price Trend & Forecast")
        past_30 = df_product.iloc[-30:]
        
        fig, ax = plt.subplots(figsize=(10, 4))
        # Gerçek Veri
        ax.plot(past_30['date'], past_30['price_avg'], label='Past (Actual)', color='blue', marker='o')
        
        # Tahmin Verisi
        ax.plot(forecast_df['date'], forecast_df['predicted_price'], label='Next 7 Days (Forecast)', color='orange', marker='x', linestyle='dashed')
        
        # Confidence Interval (Güven Aralığı) gölgelendirmesi
        # Modele duyulan güveni RMSE üzerinden +-1 standart sapma (kaba yaklaşım) olarak çizdiriyoruz.
        rmse_val = eval_metrics['RMSE']
        lower_bound = forecast_df['predicted_price'] - rmse_val
        upper_bound = forecast_df['predicted_price'] + rmse_val
        # Eksi fiyat olamayacağı için lower_bound'u 0'da sınırla
        lower_bound = lower_bound.clip(lower=0)
        
        ax.fill_between(forecast_df['date'], lower_bound, upper_bound, color='orange', alpha=0.2, label='Confidence Interval (±1 RMSE)')
        
        ax.set_title(f"Price Forecast: {selected_product}")
        ax.set_xlabel("Date")
        ax.set_ylabel(f"Average Price ({currency_symbol})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        st.pyplot(fig)
        
        st.write("---")
        st.subheader("Raw Forecast Data")
        
        # Format dataframe prices for display
        display_df = forecast_df.copy()
        display_df['predicted_price'] = display_df['predicted_price'].apply(lambda x: f"{currency_symbol}{x:.2f}")
        st.dataframe(display_df, use_container_width=True)
