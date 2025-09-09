import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import plotly.graph_objs as go
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from xgboost import XGBRegressor

# -------------------- STREAMLIT STYLES --------------------
st.set_page_config(layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .reportview-container { background: #111; color: #eee; }
    .stApp { background-color: #111; color: #eee; }
    .main .block-container {
        background-color: #1a1a1a; border-radius: 10px; padding: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .sidebar .sidebar-content {
        background-color: #222; padding: 2rem; border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .stButton>button {
        background-color: #4CAF50; color: white; border: none;
        padding: 10px 20px; border-radius: 5px; cursor: pointer;
    }
    .stButton>button:hover { background-color: #45a049; }
    .stSlider label, .stSelectbox label { color: #ddd; }
</style>
""", unsafe_allow_html=True)

st.title("LSTM + XGBoost Stock Predictor 📊")
st.markdown("Hybrid model: LSTM predicts next-step **OHLCV**, XGBoost learns residuals to refine predictions.")

# -------------------- SIDEBAR --------------------
st.sidebar.title("Stock Settings")
stock_tickers = [
    "AAPL","GOOG","MSFT","TSLA","AMZN","NVDA","JPM","V","PG",
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS",
    "HINDUNILVR.NS","SBIN.BO","LT.BO","ITC.BO","M_M.BO","AXISBANK.BO"
]
selected_ticker = st.sidebar.selectbox("Select Stock Ticker", stock_tickers)
start_date = st.sidebar.date_input("Start Date", datetime.date.today() - datetime.timedelta(days=365*2))
end_date = st.sidebar.date_input("End Date", datetime.date.today())
look_back = st.sidebar.slider("Lookback Window:", 10, 120, 60)
epochs = st.sidebar.slider("LSTM Epochs:", 10, 200, 50)
batch_size = st.sidebar.slider("Batch Size:", 16, 128, 32)
future_days = st.sidebar.slider("Future Days:", 1, 30, 10)

# XGBoost hyperparams (kept simple/robust)
xgb_n_estimators = st.sidebar.slider("XGB Trees:", 100, 800, 300, step=50)
xgb_max_depth = st.sidebar.slider("XGB Max Depth:", 2, 10, 5)
xgb_lr = st.sidebar.slider("XGB Learning Rate:", 1e-3, 0.3, 0.05)

# -------------------- RUN --------------------
if st.sidebar.button("Run Prediction"):
    st.info(f"Running hybrid LSTM + XGBoost for {selected_ticker} (lookback {look_back} days).")

    # -------- Data Fetching --------
    @st.cache_data
    def get_data(ticker, start_date, end_date):
        try:
            df = yf.download(ticker, start=start_date, end=end_date)
            return df
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            return None

    df = get_data(selected_ticker, start_date, end_date)

    if df is not None and not df.empty:
        df = df.reset_index()
        df["Date"] = pd.to_datetime(df["Date"])

        if len(df) < look_back + 30:
            st.error(f"Not enough rows for lookback={look_back}. Pick an earlier start date or smaller window.")
            st.stop()

        features = ["Open", "High", "Low", "Close", "Volume"]
        raw = df[features].copy().values

        st.subheader(f"Stock Data for {selected_ticker}")
        st.dataframe(df[["Date"] + features], use_container_width=True)

        # -------- Scaling --------
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled = scaler.fit_transform(raw)

        # -------- Dataset builder (many-to-one) --------
        def create_dataset(dataset, look_back):
            X, y = [], []
            for i in range(look_back, len(dataset)):
                X.append(dataset[i - look_back:i, :])  # sequence (look_back, n_features)
                y.append(dataset[i, :])                # next-step all features
            return np.array(X), np.array(y)

        # Train/test split in time
        train_len = int(len(scaled) * 0.8)
        train_data = scaled[:train_len, :]
        test_data = scaled[train_len - look_back:, :]

        X_train_seq, y_train = create_dataset(train_data, look_back)
        X_test_seq, y_test = create_dataset(test_data, look_back)

        if X_train_seq.size == 0:
            st.error("Unable to create training sequences. Adjust dates/lookback.")
            st.stop()

        n_features = X_train_seq.shape[2]

        # -------- LSTM Model --------
        st.subheader("1) Training Base LSTM")
        with st.spinner("Training LSTM..."):
            lstm = Sequential()
            lstm.add(LSTM(128, return_sequences=True, input_shape=(look_back, n_features)))
            lstm.add(Dropout(0.3))
            lstm.add(LSTM(128, return_sequences=False))
            lstm.add(Dropout(0.3))
            lstm.add(Dense(64))
            lstm.add(Dense(n_features))
            lstm.compile(optimizer="adam", loss="mean_squared_error")

            es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
            history = lstm.fit(
                X_train_seq, y_train,
                validation_split=0.1,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0,
                callbacks=[es]
            )

        # Plot training history
        st.subheader("LSTM Training History")
        fig, ax = plt.subplots()
        ax.plot(history.history["loss"], label="Train Loss")
        ax.plot(history.history["val_loss"], label="Val Loss")
        ax.set_title("LSTM Loss")
        ax.set_xlabel("Epochs")
        ax.set_ylabel("Loss")
        ax.legend()
        st.pyplot(fig)

        # LSTM predictions (scaled space)
        y_train_lstm = lstm.predict(X_train_seq, verbose=0)
        y_test_lstm = lstm.predict(X_test_seq, verbose=0)

        # -------- Build XGB residual learners (one per feature) --------
        st.subheader("2) Training XGBoost on Residuals")
        # Features to XGB = flattened sequence + LSTM base prediction
        def make_xgb_features(X_seq, y_lstm):
            n = X_seq.shape[0]
            X_flat = X_seq.reshape(n, -1)          # (n, look_back * n_features)
            return np.hstack([X_flat, y_lstm])     # concat base prediction

        X_train_xgb = make_xgb_features(X_train_seq, y_train_lstm)
        X_test_xgb = make_xgb_features(X_test_seq, y_test_lstm)

        # Targets = residuals in scaled space
        residual_train = y_train - y_train_lstm
        residual_test = y_test - y_test_lstm

        xgb_models = []
        for j in range(n_features):
            model = XGBRegressor(
                n_estimators=xgb_n_estimators,
                max_depth=xgb_max_depth,
                learning_rate=xgb_lr,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                objective="reg:squarederror",
                n_jobs=4,
                random_state=42
            )
            model.fit(X_train_xgb, residual_train[:, j])
            xgb_models.append(model)

        # -------- Validation: LSTM + XGB --------
        xgb_residual_pred = np.column_stack([m.predict(X_test_xgb) for m in xgb_models])
        y_test_hybrid = y_test_lstm + xgb_residual_pred  # still scaled
        # Inverse transform to original units
        y_test_inv = scaler.inverse_transform(y_test)
        y_test_hybrid_inv = scaler.inverse_transform(y_test_hybrid)

        # Plot Close only for clarity
        st.subheader("Validation: Actual vs Predicted (Close)")
        test_dates = df["Date"].iloc[train_len:].iloc[look_back:]
        fig_val = go.Figure()
        fig_val.add_trace(go.Scatter(
            x=test_dates, y=y_test_inv[:, 3], mode="lines", name="Actual Close",
            line=dict(width=2)
        ))
        fig_val.add_trace(go.Scatter(
            x=test_dates, y=y_test_hybrid_inv[:, 3], mode="lines", name="Predicted Close (LSTM+XGB)",
            line=dict(width=2)
        ))
        fig_val.update_layout(
            title="Hybrid Model Validation",
            xaxis_title="Date", yaxis_title="Price",
            template="plotly_dark", hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_val, use_container_width=True)

        # -------- Future Forecast (iterative) --------
        st.subheader(f"Future Forecast (Next {future_days} Days, OHLCV)")
        # Start with last look_back rows (scaled)
        rolling_seq = scaled[-look_back:, :].copy()
        future_preds_scaled = []

        for _ in range(future_days):
            # LSTM base
            base_pred = lstm.predict(rolling_seq.reshape(1, look_back, n_features), verbose=0)[0]
            # XGB residual
            xgb_feat = np.hstack([rolling_seq.reshape(1, -1), base_pred.reshape(1, -1)])
            residual_pred = np.array([m.predict(xgb_feat)[0] for m in xgb_models])
            final_scaled = base_pred + residual_pred
            future_preds_scaled.append(final_scaled)
            # roll window with the new predicted step
            rolling_seq = np.vstack([rolling_seq[1:], final_scaled])

        future_preds_scaled = np.array(future_preds_scaled)
        future_preds = scaler.inverse_transform(future_preds_scaled)

        last_date = df["Date"].iloc[-1]
        future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, future_days + 1)]
        prediction_df = pd.DataFrame(future_preds, columns=features)
        prediction_df.insert(0, "Date", future_dates)

        st.dataframe(prediction_df, use_container_width=True)

    else:
        st.error("No data found for the selected ticker. Please try a different one.")
