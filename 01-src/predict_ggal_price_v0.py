import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             root_mean_squared_error)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from ta.momentum import StochRSIIndicator
from ta.trend import MACD
from xgboost import XGBRegressor

# Set style
sns.set(style="whitegrid")

# Define date range (10 years)
end = pd.to_datetime("2025-07-25")
start = end - datetime.timedelta(days=365 * 10)

# Download data
ggal_ba = yf.download("GGAL.BA", start=start, end=end, auto_adjust=False)
ggal_adr = yf.download("GGAL", start=start, end=end, auto_adjust=False)
spy = yf.download("^GSPC", start=start, end=end, auto_adjust=False)
merval = yf.download("^MERV", start=start, end=end, auto_adjust=False)

# Merge and prepare dataset
df = pd.DataFrame(index=ggal_ba.index)

# GGAL.BA candlestick data
df["GGAL_BA_Open"] = ggal_ba["Open"]
df["GGAL_BA_High"] = ggal_ba["High"]
df["GGAL_BA_Low"] = ggal_ba["Low"]
df["GGAL_BA_Close"] = ggal_ba["Close"]
df["GGAL_BA_AdjClose"] = ggal_ba["Adj Close"]
df["GGAL_BA_Volume"] = ggal_ba["Volume"]

# GGAL (ADR) candlestick data
df["GGAL_ADR_Open"] = ggal_adr["Open"]
df["GGAL_ADR_High"] = ggal_adr["High"]
df["GGAL_ADR_Low"] = ggal_adr["Low"]
df["GGAL_ADR_Close"] = ggal_adr["Close"]
df["GGAL_ADR_AdjClose"] = ggal_adr["Adj Close"]
df["GGAL_ADR_Volume"] = ggal_adr["Volume"]

# External market data
df["SP500"] = spy["Adj Close"]
df["MERVAL"] = merval["Adj Close"]

# Calculate CCL using GGAL ADR and GGAL.BA
adr_ratio = 10
df["CCL"] = (adr_ratio * df["GGAL_BA_AdjClose"]) / df["GGAL_ADR_AdjClose"]

# Daily returns
df["GGAL_BA_Return"] = df["GGAL_BA_AdjClose"].pct_change()
df["GGAL_ADR_Return"] = df["GGAL_ADR_AdjClose"].pct_change()

# Define target: next-day GGAL.BA price
# df['Target'] = df['GGAL_BA_AdjClose'].shift(-1)
df["Target"] = df["GGAL_BA_Open"].shift(-1)

# Drop all rows with any NaNs (including target NaN in last row)
df.dropna(inplace=True)

# Moving averages
for window in [10, 25, 200]:
    df[f"GGAL_BA_MA{window}"] = df["GGAL_BA_AdjClose"].rolling(window).mean()
    df[f"GGAL_ADR_MA{window}"] = df["GGAL_ADR_AdjClose"].rolling(window).mean()


# Technical indicators
def add_technical_indicators(df, column_prefix, price_column):
    stoch = StochRSIIndicator(close=df[price_column], window=14)
    macd = MACD(close=df[price_column])
    df[f"{column_prefix}_StochRSI"] = stoch.stochrsi()
    df[f"{column_prefix}_MACD"] = macd.macd_diff()
    return df


df = add_technical_indicators(df, "GGAL_BA", "GGAL_BA_AdjClose")
df = add_technical_indicators(df, "GGAL_ADR", "GGAL_ADR_AdjClose")

# Candlestick-derived features for GGAL.BA
df["GGAL_BA_Range"] = df["GGAL_BA_High"] - df["GGAL_BA_Low"]
df["GGAL_BA_Body"] = abs(df["GGAL_BA_Close"] - df["GGAL_BA_Open"])
df["GGAL_BA_Upper_Shadow"] = df["GGAL_BA_High"] - df[
    ["GGAL_BA_Open", "GGAL_BA_Close"]
].max(axis=1)
df["GGAL_BA_Lower_Shadow"] = (
    df[["GGAL_BA_Open", "GGAL_BA_Close"]].min(axis=1) - df["GGAL_BA_Low"]
)

# Candlestick-derived features for GGAL ADR
df["GGAL_ADR_Range"] = df["GGAL_ADR_High"] - df["GGAL_ADR_Low"]
df["GGAL_ADR_Body"] = abs(df["GGAL_ADR_Close"] - df["GGAL_ADR_Open"])
df["GGAL_ADR_Upper_Shadow"] = df["GGAL_ADR_High"] - df[
    ["GGAL_ADR_Open", "GGAL_ADR_Close"]
].max(axis=1)
df["GGAL_ADR_Lower_Shadow"] = (
    df[["GGAL_ADR_Open", "GGAL_ADR_Close"]].min(axis=1) - df["GGAL_ADR_Low"]
)

# Feature selection
features = df.drop(columns=["Target"])
target = df["Target"]

# --- Time-based train/test split ---
test_size_days = 30
X_train, X_test = features.iloc[:-test_size_days], features.iloc[-test_size_days:]
y_train, y_test = target.iloc[:-test_size_days], target.iloc[-test_size_days:]

# Initial model for feature importance
initial_model = XGBRegressor(
    n_estimators=100, learning_rate=0.1, tree_method="hist", device="cuda"
)
initial_model.fit(X_train, y_train)

# Plot feature importances
importances = pd.Series(initial_model.feature_importances_, index=features.columns)
# importances.sort_values().tail(15).plot(kind='barh', figsize=(10, 6), title='Top Feature Importances')

# Feature selection using XGBoost
feature_importance = pd.Series(
    initial_model.feature_importances_, index=features.columns
).sort_values(ascending=False)
# print("Feature Importance:\n", feature_importance)

# Filter features based on importance (top 15 features)
top_features = feature_importance.head(15).index
X_train_selected = X_train[top_features]
X_test_selected = X_test[top_features]

# Final model
# --- Hyperparameter search ---
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
    "gamma": [0, 0.1, 0.3],
    "reg_alpha": [0, 0.1],
    "reg_lambda": [1, 2],
}

model = XGBRegressor(tree_method="hist", random_state=42, device="cuda")
search = RandomizedSearchCV(
    model,
    param_grid,
    n_iter=20,
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1,
)
search.fit(X_train_selected, y_train)

# --- Best model ---
best_model = search.best_estimator_

# Predictions
model = best_model
y_pred = model.predict(X_test_selected)
y_pred

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}")

# Predict next day's price using first row of X_test
first_test_row = X_test[top_features].iloc[0:1]
next_day_pred = model.predict(first_test_row)[0]
prediction_date = X_test.index[0] + datetime.timedelta(days=1)

print(
    f"Predicted GGAL.BA Adj Close for {prediction_date.strftime('%Y-%m-%d')}: {next_day_pred:.2f}"
)
print(
    f"Actual GGAL.BA Adj Close for {prediction_date.strftime('%Y-%m-%d')}: {y_test.iloc[0]:.2f}"
)

# Plot actual vs predicted
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.title("GGAL.BA - Actual vs Predicted")
plt.xlabel("Samples")
plt.ylabel("Adj Close Price")
plt.legend()
plt.grid(True)
plt.show()
