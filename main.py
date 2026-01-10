"""
MarketSense IDX (Streamlit App)
==============================

Purpose
-------
Forecast STOCK PRICE RANGE (Support & Resistance) for IDX stocks
using a Deep Learning LSTM+CNN model.

Model Output (trained):
- Target_High_Ret = log(High_horizon / Close_t)
- Target_Low_Ret  = log(Low_horizon  / Close_t)

IMPORTANT:
- Model predicts EXTREME RANGE at END of horizon
- NOT daily prices
- NOT price path
"""

# ======================================================
# IMPORTS
# ======================================================
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
import joblib

from pathlib import Path
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model

# ======================================================
# STREAMLIT CONFIG
# ======================================================
st.set_page_config(page_title="MarketSense IDX", layout="wide")

# ======================================================
# PATH CONFIG (FIXED: All constants defined upfront)
# ======================================================
APP_DIR = Path(__file__).parent

MODEL_PATH = APP_DIR / "LSTM_CNN_model.keras"
SCALER_X_PATH = APP_DIR / "scaler_x.pkl"
SCALER_Y_PATH = APP_DIR / "scaler_y.pkl"

# Fixed parameters
HORIZON = 5  # Always 5 days
LOOKBACK_WINDOW = 60  # Always 60 days for model input
DISPLAY_DAYS = 365  # Show 1 year of historical data on chart
FINE_TUNE_EPOCHS = 10  # Fine-tune epochs

# ======================================================
# LOAD MODEL & SCALERS
# ======================================================
def load_assets():
    """Load fresh model each time (not cached) for fine-tuning"""
    model = load_model(MODEL_PATH, compile=False)
    model.compile(optimizer='adam', loss='mse')  # Need to compile for training
    return model

@st.cache_resource
def load_scalers():
    """Scalers can be cached (they don't change)"""
    scaler_x = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)
    return scaler_x, scaler_y

# ======================================================
# DATA FETCH
# ======================================================
@st.cache_data(ttl=600)
def fetch_idx_data(ticker: str, days_back: int):
    symbol = ticker.upper().strip()
    if not symbol.endswith(".JK"):
        symbol += ".JK"

    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)

    df = yf.download(symbol, start=start_date, end=end_date, progress=False)

    if df.empty:
        raise ValueError("Data kosong dari Yahoo Finance")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # KEEP INDEX AS DATETIME (like Colab), just add Date column
    df['Date'] = df.index
    return df

# ======================================================
# FEATURE ENGINEERING (IDENTIK DENGAN COLAB)
# ======================================================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))
    df["LogReturn_Lag1"] = df["LogReturn"].shift(1)
    df["LogReturn_Lag2"] = df["LogReturn"].shift(2)
    df["LogReturn_Lag3"] = df["LogReturn"].shift(3)

    # ATR
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    df["ATR_14"] = tr.rolling(14).mean()

    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26

    # Volume Change
    df["VolChange"] = df["Volume"].pct_change()

    # FUTURE FEATURES (INI KUNCI – SAMA DENGAN TRAINING)
    df["Future_High"] = df["High"].shift(-HORIZON).rolling(HORIZON).max()
    df["Future_Low"]  = df["Low"].shift(-HORIZON).rolling(HORIZON).min()

    return df

# ======================================================
# BUILD INPUT WINDOW (SAMA SEPERTI COLAB)
# ======================================================
def build_model_input(df, timesteps, scaler_x):
    feature_cols = [
        "LogReturn","LogReturn_Lag1","LogReturn_Lag2","LogReturn_Lag3",
        "ATR_14","RSI_14","MACD","VolChange",
        "Future_High","Future_Low"
    ]

    # CRITICAL: Buat df_latest yang mencakup SEMUA data (seperti Colab)
    df_latest = df[feature_cols].copy()
    
    # Replace infinity dengan NaN
    df_latest.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # FORWARD FILL & BACKWARD FILL (seperti Colab)
    df_latest = df_latest.ffill().bfill()

    # Transform dengan scaler
    X_latest_scaled = scaler_x.transform(df_latest.values)
    
    # Ambil sequence TERAKHIR
    if len(X_latest_scaled) < timesteps:
        raise ValueError(f"Data tidak cukup untuk window model. Butuh {timesteps}, ada {len(X_latest_scaled)}")
    
    last_sequence = X_latest_scaled[-timesteps:]
    X = last_sequence.reshape(1, timesteps, len(feature_cols))
    
    return X, df_latest

# ======================================================
# PREPARE TRAINING DATA FOR FINE-TUNING (SAMA SEPERTI COLAB)
# ======================================================
def prepare_training_data(df, timesteps, scaler_x, scaler_y):
    feature_cols = [
        "LogReturn","LogReturn_Lag1","LogReturn_Lag2","LogReturn_Lag3",
        "ATR_14","RSI_14","MACD","VolChange",
        "Future_High","Future_Low"
    ]
    target_cols = ["Target_High_Ret", "Target_Low_Ret"]
    
    # Buat df_train: buang baris yang target-nya NaN
    df_train = df.dropna(subset=target_cols).copy()
    
    # Replace infinity dengan NaN
    df_train.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_train = df_train.dropna()
    
    if len(df_train) < timesteps:
        return None, None  # Not enough data for training
    
    # Transform data
    X_train_scaled = scaler_x.transform(df_train[feature_cols])
    y_train_scaled = scaler_y.transform(df_train[target_cols])
    
    # Build sequences (TANPA - HORIZON, seperti fix Colab)
    X, y = [], []
    for i in range(timesteps, len(X_train_scaled)):
        X.append(X_train_scaled[i-timesteps:i])
        y.append(y_train_scaled[i])
    
    if len(X) == 0:
        return None, None
        
    return np.array(X), np.array(y)

# ======================================================
# HEADER
# ======================================================
st.title("MarketSense IDX")
st.caption("AI-Based Support & Resistance Forecast (LSTM + CNN)")
st.info(f"📊 **Fixed Settings:** Horizon: {HORIZON} days | Lookback Window: {LOOKBACK_WINDOW} days | Chart Display: 1 Year")

# ======================================================
# LOAD ASSETS
# ======================================================
try:
    scaler_x, scaler_y = load_scalers()
    # Load model fresh each time (for fine-tuning)
    model = load_assets()
    timesteps = model.input_shape[1]
except Exception as e:
    st.error("❌ Gagal load model / scaler")
    st.exception(e)
    st.stop()

# ======================================================
# UI INPUT (SIMPLIFIED - ONLY TICKER)
# ======================================================
ticker = st.text_input("🔍 Masukkan Kode Saham IDX", placeholder="Contoh: BBCA, TLKM, ANTM", key="ticker_input")

# ======================================================
# RUN
# ======================================================
if st.button("🚀 Analyze & Predict", type="primary", use_container_width=True):

    if not ticker:
        st.error("❌ Kode saham belum diisi")
        st.stop()

    try:
        # ===== LOAD DATA (fetch enough for 1 year display + lookback) =====
        with st.spinner("📥 Mengunduh data..."):
            # Fetch more data to ensure we have 1 year for display
            total_days_needed = DISPLAY_DAYS + LOOKBACK_WINDOW + 30  # Buffer for weekends/holidays
            df = fetch_idx_data(ticker, total_days_needed)
            df = add_features(df)
            
            # Add Target columns for fine-tuning
            df["Target_High_Ret"] = np.log(df["Future_High"] / df["Close"])
            df["Target_Low_Ret"] = np.log(df["Future_Low"] / df["Close"])

        st.success(f"✅ Berhasil mengunduh {len(df)} data points untuk {ticker.upper()}")

        # ===== FINE-TUNE MODEL (SAMA SEPERTI COLAB) =====
        with st.spinner("🧠 Fine-tuning model dengan data terbaru..."):
            # Prepare training data
            X_train, y_train = prepare_training_data(df, timesteps, scaler_x, scaler_y)
            
            if X_train is not None and len(X_train) > 0:
                # Fine-tune the model
                model.fit(X_train, y_train, epochs=FINE_TUNE_EPOCHS, batch_size=32, verbose=0)
                st.success(f"✅ Model di-fine-tune dengan {len(X_train)} samples")
            else:
                st.warning("⚠️ Data tidak cukup untuk fine-tuning, menggunakan model frozen")

        # ===== MODEL PREDICTION (LOGIC SAMA DENGAN COLAB) =====
        with st.spinner("🤖 Menjalankan prediksi AI..."):
            X, df_latest = build_model_input(df, timesteps, scaler_x)
            y_scaled = model.predict(X, verbose=0)
            y_actual = scaler_y.inverse_transform(y_scaled)

        # Hasil Prediksi
        high_ret = float(y_actual[0, 0])
        low_ret  = float(y_actual[0, 1])

        # HARGA TERAKHIR SEBENARNYA (Real Time)
        current_price = float(df["Close"].iloc[-1])

        # Hitung Harga Prediksi
        ai_high_price = current_price * np.exp(high_ret)
        ai_low_price  = current_price * np.exp(low_ret)

        # ======================================================
        # ANALISIS TREN OTOMATIS (IDENTIK COLAB)
        # ======================================================
        threshold = 0.5
        
        # 1. Hitung Midpoint (Garis Tengah AI)
        ai_midpoint = (ai_high_price + ai_low_price) / 2

        # 2. Hitung Jarak (Upside vs Downside)
        upside_potential = ai_high_price - current_price
        downside_risk    = current_price - ai_low_price

        # 3. Hitung Persentase Perubahan ke Midpoint
        trend_strength = ((ai_midpoint - current_price) / current_price) * 100

        # 4. Tentukan Status Tren
        if trend_strength > threshold:
            trend_status = "🚀 BULLISH"
            trend_desc = "AI memprediksi potensi kenaikan lebih dominan."
            trend_color = "green"
        elif trend_strength < -threshold:
            trend_status = "🔻 BEARISH"
            trend_desc = "AI memprediksi tekanan penurunan lebih besar."
            trend_color = "red"
        else:
            trend_status = "↔️ NEUTRAL"
            trend_desc = "Harga berada di sekitar fair value AI."
            trend_color = "gray"

        # ======================================================
        # PREPARE PLOT DATA (1 YEAR HISTORICAL + FORECAST)
        # ======================================================
        # Get last 1 year of data for display
        df_display = df.tail(DISPLAY_DAYS).copy()
        
        last_date = df["Date"].iloc[-1]
        future_dates = pd.bdate_range(start=last_date, periods=HORIZON + 1)

        res_line = np.full(len(future_dates), ai_high_price)
        sup_line = np.full(len(future_dates), ai_low_price)

        # ======================================================
        # PLOT WITH GREEN AREA BETWEEN SUPPORT & RESISTANCE
        # ======================================================
        fig = go.Figure()

        # Historical Close (1 year)
        fig.add_trace(go.Scatter(
            x=df_display["Date"], 
            y=df_display["Close"],
            name="Historical Close",
            line=dict(color="white", width=2),
            hovertemplate="Date: %{x}<br>Price: Rp %{y:,.0f}<extra></extra>"
        ))

        # Green filled area between Support and Resistance
        fig.add_trace(go.Scatter(
            x=future_dates, 
            y=res_line,
            mode="lines",
            name="Resistance",
            line=dict(color="lime", width=2, dash="dot"),
            showlegend=True,
            hovertemplate="Resistance: Rp %{y:,.0f}<extra></extra>"
        ))

        fig.add_trace(go.Scatter(
            x=future_dates, 
            y=sup_line,
            mode="lines",
            fill='tonexty',  # Fill to previous trace (resistance)
            fillcolor='rgba(0, 255, 0, 0.2)',  # Green with transparency
            name="Support",
            line=dict(color="red", width=2, dash="dot"),
            showlegend=True,
            hovertemplate="Support: Rp %{y:,.0f}<extra></extra>"
        ))

        fig.update_layout(
            template="plotly_dark",
            height=600,
            title=f"{ticker.upper()} | {HORIZON}-Day Support & Resistance Forecast | {trend_status}",
            xaxis_title="Date",
            yaxis_title="Price (IDR)",
            hovermode="x unified",
            legend=dict(
                x=0.01,
                y=0.99,
                bgcolor="rgba(0,0,0,0.5)"
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        # ======================================================
        # METRICS
        # ======================================================
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current Price", f"Rp {int(current_price):,}")
        
        with col2:
            resistance_change = ((ai_high_price - current_price) / current_price) * 100
            st.metric(
                "Resistance", 
                f"Rp {int(ai_high_price):,}",
                f"+{resistance_change:.2f}%"
            )
        
        with col3:
            support_change = ((ai_low_price - current_price) / current_price) * 100
            st.metric(
                "Support", 
                f"Rp {int(ai_low_price):,}",
                f"{support_change:.2f}%"
            )
        
        with col4:
            st.metric("AI Trend", trend_status)

        # ======================================================
        # ADDITIONAL INSIGHTS
        # ======================================================
        st.markdown("---")
        st.subheader("📊 Detailed Analysis")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.markdown(f"**Trend Signal:** {trend_status}")
            st.markdown(f"**Description:** {trend_desc}")
            st.markdown(f"**Trend Strength:** {abs(trend_strength):.2f}%")
        
        with col_b:
            st.markdown(f"**Upside Potential:** Rp {int(upside_potential):,} ({resistance_change:.2f}%)")
            st.markdown(f"**Downside Risk:** Rp {int(downside_risk):,} ({abs(support_change):.2f}%)")
            st.markdown(f"**AI Midpoint:** Rp {int(ai_midpoint):,}")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.exception(e)

st.markdown("---")
st.caption("⚠️ **Disclaimer:** Prediksi ini hanya untuk referensi edukasi, bukan rekomendasi investasi.")
st.caption(f"🔧 **Model Parameters:** Horizon={HORIZON} days | Lookback={LOOKBACK_WINDOW} days | Fine-tune Epochs={FINE_TUNE_EPOCHS}")