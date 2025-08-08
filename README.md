# Stock Forecasting API

## Setup
```bash
git clone <your-repo>
cd <repo>
pip install -r requirements.txt
python app.py
```

## Usage
```json
POST /predict
{
  "ticker": "AAPL"
}
```

Returns JSON with `predicted_price`.

## Notes
- Put your trained model at model/lstm_model.h5
- Use preprocessed data in data/aapl_data.csv