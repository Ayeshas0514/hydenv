import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Import model functions from your Streamlit app (app1.py)
# Make sure app1.py is in the same folder
from app1 import mock_lstm_forecast, generate_past_aqi

# -------- Load & prepare data --------
df = pd.read_csv("hyderabad_aqi_dataset_2017_sep2025.csv")

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# Keep relevant columns and drop rows missing AQI
df = df[['date', 'AQI', 'temp', 'humidity']].dropna(subset=['AQI'])

# Resample hourly and interpolate (use lowercase 'h' to avoid FutureWarning)
df = df.set_index('date').resample('h').mean().interpolate()

# -------- Build sequences for evaluation --------
# Ensure we have at least 15 days of hourly data (for safety)
if len(df) < 15*24:
    raise SystemExit("Not enough data (need at least 15 days of hourly AQI).")

# Use last 8 days as context (input) and last 7 days as ground-truth
past_seq = df['AQI'].iloc[-(8*24):-(1*24)].tolist()  # 7 days of input context
actual_seq = df['AQI'].iloc[-(7*24):].tolist()       # last 7 days (168 hours) actual

# Safety checks
if len(past_seq) == 0 or len(actual_seq) == 0:
    raise SystemExit("Could not extract past/actual sequences. Check data continuity.")

print(f"Lengths -> past_seq: {len(past_seq)}, actual_seq: {len(actual_seq)}")

# -------- Generate prediction using your mock LSTM --------
# The mock function expects a past list; it returns a list of 168 hourly forecasts
predicted_full = mock_lstm_forecast(past_seq)

# Align lengths - take the last len(actual_seq) points of the prediction
predicted_seq = predicted_full[-len(actual_seq):]

# Convert to numpy arrays and ensure numeric dtype
y_true = np.array(actual_seq, dtype=float)
y_pred = np.array(predicted_seq, dtype=float)

# If any NaNs present, stop
if np.isnan(y_true).any() or np.isnan(y_pred).any():
    raise SystemExit("NaNs detected in true or predicted arrays. Check preprocessing.")

# -------- Compute metrics --------
mse = mean_squared_error(y_true, y_pred)   # returns MSE
rmse = np.sqrt(mse)                        # compute RMSE manually
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
print(f"R² Score: {r2:.3f}")

# -------- Plot actual vs predicted --------
plt.figure(figsize=(12,5))
plt.plot(y_true, label='Actual AQI', marker='o', linewidth=1)
plt.plot(y_pred, label='Predicted AQI', marker='x', linewidth=1)
plt.title('AQI Forecast vs Actual (last 7 days)')
plt.xlabel('Hour index (0..167)')
plt.ylabel('AQI')
plt.legend()
plt.tight_layout()
plt.show()
