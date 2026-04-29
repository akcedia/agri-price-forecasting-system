# 🌾 Agri Price Forecasting & Decision Support System

An end-to-end Machine Learning pipeline and interactive dashboard for predicting agricultural prices and generating data-driven **SELL / HOLD** decisions.

## 🚀 Features
- **Data-Source Independent**: Upload any CSV or Excel file. The system features a Dynamic Column Mapper to understand and parse your unique data schema.
- **Automated Feature Engineering**: Automatically generates time-series features (lags, 7-day & 30-day rolling averages, volatility, seasonality).
- **Machine Learning**: Uses `XGBoost Regressor` trained on chronological data splits to avoid data leakage.
- **Auto-Regressive Forecasting**: Predicts prices 7 days into the future dynamically.
- **AI Decision Engine**: Generates simple HOLD (wait for price to increase) or SELL (price may drop) signals based on threshold constraints.
- **Interactive Dashboard**: Built with Streamlit, enabling users to effortlessly view historical trends vs future forecasts.

## 🧠 Architecture
- `app/streamlit_app.py`: The user interface and pipeline orchestrator.
- `src/data_loader.py`: Handles loading of CSV/Excel files.
- `src/adapters.py`: Normalizes disparate agricultural datasets into a strict standard schema.
- `src/features.py`: Computes sequential ML features securely handling missing data for small/aggregated datasets.
- `src/model.py` & `evaluate.py`: Core XGBoost training loop and MAE/RMSE calculations.
- `src/predict.py`: Handles 7-day auto-regressive logic.

## 💻 How to Run Locally

1. **Install Requirements**
```bash
pip install -r requirements.txt
```

2. **Start the Dashboard**
```bash
python -m streamlit run app/streamlit_app.py
```

3. **Use the Application**
- Open `localhost:8501` in your web browser.
- Upload any agricultural pricing dataset via the sidebar.
- Map your columns if the dataset is not natively recognized.
- Select your product and view the ML forecasts!

## 🛠️ Tech Stack
- **Python 3+**
- **Pandas & NumPy** (Data Processing)
- **Scikit-Learn & XGBoost** (Machine Learning)
- **Streamlit** (UI / Dashboard)
- **Matplotlib** (Visualization)

