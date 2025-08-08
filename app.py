from flask import Flask, request, jsonify
from utils.preprocess import get_latest_input_sequence
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)
model = tf.keras.models.load_model("model/lstm_model.h5", compile=False)
model.compile(optimizer='adam', loss='mse')


@app.route("/")
def index():
    return "Welcome to the Stock Forecasting API!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        X = get_latest_input_sequence()
        y_pred = model.predict(X)
        return jsonify({
            "predicted_price": float(y_pred.flatten()[0]),
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"})

if __name__ == "__main__":
    app.run(debug=True)
