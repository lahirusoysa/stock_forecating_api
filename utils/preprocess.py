import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def get_latest_input_sequence(window_size=30):
    df = pd.read_csv("data/aapl_data.csv")
    feature_cols = ['close', 'volume', 'sentiment_score', 'ma_7', 'ma_30']
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    sequence = df[feature_cols].iloc[-window_size:].values
    return np.expand_dims(sequence, axis=0)