import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# Load the model and data
model = tf.keras.models.load_model("model/lstm_model.h5", compile=False)
model.compile(optimizer='adam', loss='mse')
data = pd.read_csv("data/aapl_data.csv")

# Preprocess input
def get_input_sequence(window_size=30):
    feature_cols = ['close', 'volume', 'sentiment_score', 'ma_7', 'ma_30']
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(data[feature_cols])
    sequence = scaled_features[-window_size:]
    return np.expand_dims(sequence, axis=0), scaler

# Streamlit App
st.set_page_config(page_title="AAPL Stock Predictor", layout="centered")
st.title("📈 AAPL Stock Price Forecasting")

if st.button("Predict Tomorrow's Price"):
    input_seq, scaler = get_input_sequence()
    prediction = model.predict(input_seq)

    # Denormalize the prediction to dollar value
    dummy_input = np.zeros((1, len(['close', 'volume', 'sentiment_score', 'ma_7', 'ma_30'])))
    dummy_input[0][0] = prediction[0][0]
    denorm_pred = scaler.inverse_transform(dummy_input)[0][0]

    # Calculate a simple confidence interval (±2% as a placeholder)
    lower_bound = denorm_pred * 0.98
    upper_bound = denorm_pred * 1.02

    st.success(f"📊 Predicted Closing Price: ${denorm_pred:.2f}")
    st.caption(f"Confidence Interval: ${lower_bound:.2f} - ${upper_bound:.2f}")

    # Plot historical vs predicted prices
    past_prices = scaler.inverse_transform(scaler.transform(data[['close', 'volume', 'sentiment_score', 'ma_7', 'ma_30']]))[:, 0]
    dates = pd.to_datetime(data['date'])

    plt.figure(figsize=(10, 5))
    plt.plot(dates[-60:], past_prices[-60:], label='Past Prices')
    plt.scatter(dates.iloc[-1] + pd.Timedelta(days=1), denorm_pred, color='red', label='Predicted Price')
    plt.fill_between([dates.iloc[-1] + pd.Timedelta(days=1)], lower_bound, upper_bound, color='orange', alpha=0.3, label='Confidence Interval')
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.title('Past Prices vs. Predicted Price')
    plt.legend()
    st.pyplot(plt)

st.markdown("---")
st.markdown("Developed as part of a research project using LSTM and sentiment analysis for financial forecasting.")
