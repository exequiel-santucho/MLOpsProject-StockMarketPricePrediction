import datetime
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from ta.momentum import StochRSIIndicator
from ta.trend import MACD
from xgboost import XGBRegressor

sns.set(style="whitegrid")


def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def download_data(start, end):
    ggal_ba = yf.download("GGAL.BA", start=start, end=end, auto_adjust=False)
    ggal_adr = yf.download("GGAL", start=start, end=end, auto_adjust=False)
    spy = yf.download("^GSPC", start=start, end=end, auto_adjust=False)
    merval = yf.download("^MERV", start=start, end=end, auto_adjust=False)
    return ggal_ba, ggal_adr, spy, merval


def merge_data(ggal_ba, ggal_adr, spy, merval):
    df = pd.DataFrame(index=ggal_ba.index)

    df["GGAL_BA_Open"] = ggal_ba["Open"]
    df["GGAL_BA_High"] = ggal_ba["High"]
    df["GGAL_BA_Low"] = ggal_ba["Low"]
    df["GGAL_BA_Close"] = ggal_ba["Close"]
    df["GGAL_BA_AdjClose"] = ggal_ba["Adj Close"]
    df["GGAL_BA_Volume"] = ggal_ba["Volume"]

    df["GGAL_ADR_Open"] = ggal_adr["Open"]
    df["GGAL_ADR_High"] = ggal_adr["High"]
    df["GGAL_ADR_Low"] = ggal_adr["Low"]
    df["GGAL_ADR_Close"] = ggal_adr["Close"]
    df["GGAL_ADR_AdjClose"] = ggal_adr["Adj Close"]
    df["GGAL_ADR_Volume"] = ggal_adr["Volume"]

    df["SP500"] = spy["Adj Close"]
    df["MERVAL"] = merval["Adj Close"]

    adr_ratio = 10
    df["CCL"] = (adr_ratio * df["GGAL_BA_AdjClose"]) / df["GGAL_ADR_AdjClose"]

    df["GGAL_BA_Return"] = df["GGAL_BA_AdjClose"].pct_change()
    df["GGAL_ADR_Return"] = df["GGAL_ADR_AdjClose"].pct_change()
    df["Target"] = df["GGAL_BA_Open"].shift(-1)

    df.dropna(inplace=True)

    return df


def add_moving_averages(df):
    for window in [10, 25, 200]:
        df[f"GGAL_BA_MA{window}"] = df["GGAL_BA_AdjClose"].rolling(window).mean()
        df[f"GGAL_ADR_MA{window}"] = df["GGAL_ADR_AdjClose"].rolling(window).mean()
    return df


def add_technical_indicators(df, column_prefix, price_column):
    stoch = StochRSIIndicator(close=df[price_column], window=14)
    macd = MACD(close=df[price_column])
    df[f"{column_prefix}_StochRSI"] = stoch.stochrsi()
    df[f"{column_prefix}_MACD"] = macd.macd_diff()
    return df


def add_candlestick_features(df):
    df["GGAL_BA_Range"] = df["GGAL_BA_High"] - df["GGAL_BA_Low"]
    df["GGAL_BA_Body"] = abs(df["GGAL_BA_Close"] - df["GGAL_BA_Open"])
    df["GGAL_BA_Upper_Shadow"] = df["GGAL_BA_High"] - df[
        ["GGAL_BA_Open", "GGAL_BA_Close"]
    ].max(axis=1)
    df["GGAL_BA_Lower_Shadow"] = (
        df[["GGAL_BA_Open", "GGAL_BA_Close"]].min(axis=1) - df["GGAL_BA_Low"]
    )

    df["GGAL_ADR_Range"] = df["GGAL_ADR_High"] - df["GGAL_ADR_Low"]
    df["GGAL_ADR_Body"] = abs(df["GGAL_ADR_Close"] - df["GGAL_ADR_Open"])
    df["GGAL_ADR_Upper_Shadow"] = df["GGAL_ADR_High"] - df[
        ["GGAL_ADR_Open", "GGAL_ADR_Close"]
    ].max(axis=1)
    df["GGAL_ADR_Lower_Shadow"] = (
        df[["GGAL_ADR_Open", "GGAL_ADR_Close"]].min(axis=1) - df["GGAL_ADR_Low"]
    )
    return df


def train_model(X_train, y_train):
    model = XGBRegressor(
        n_estimators=100, learning_rate=0.1, tree_method="hist", device="gpu"
    )  # device='cpu' if not GPU acceleration
    model.fit(X_train, y_train)
    return model


def perform_hyperparameter_search(X_train, y_train):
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

    model = XGBRegressor(
        tree_method="hist", random_state=42, device="gpu"
    )  # device='cpu' if not GPU acceleration
    search = RandomizedSearchCV(
        model,
        param_grid,
        n_iter=20,
        cv=3,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        verbose=1,
        random_state=42,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    return y_pred


def plot_predictions(y_test, y_pred):
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values, label="Actual")
    plt.plot(y_pred, label="Predicted")
    plt.title("GGAL.BA - Actual vs Predicted")
    plt.xlabel("Days")
    plt.ylabel("Open Price ($ARS)")
    plt.legend()
    plt.grid(True)
    plt.show()


def main():
    set_seed(42)

    end = pd.to_datetime("2025-07-25")
    years = 8  # Tested with 5 to 10 years
    start = end - datetime.timedelta(days=365 * years)

    ggal_ba, ggal_adr, spy, merval = download_data(start, end)
    df = merge_data(ggal_ba, ggal_adr, spy, merval)
    df = add_moving_averages(df)
    df = add_technical_indicators(df, "GGAL_BA", "GGAL_BA_AdjClose")
    df = add_technical_indicators(df, "GGAL_ADR", "GGAL_ADR_AdjClose")
    df = add_candlestick_features(df)

    features = df.drop(columns=["Target"])
    target = df["Target"]

    test_size_days = 30
    X_train, X_test = features.iloc[:-test_size_days], features.iloc[-test_size_days:]
    y_train, y_test = target.iloc[:-test_size_days], target.iloc[-test_size_days:]

    initial_model = train_model(X_train, y_train)
    importance = pd.Series(
        initial_model.feature_importances_, index=features.columns
    ).sort_values(ascending=False)
    top_features = importance.head(15).index

    X_train_sel = X_train[top_features]
    X_test_sel = X_test[top_features]

    best_model = perform_hyperparameter_search(X_train_sel, y_train)
    y_pred = evaluate_model(best_model, X_test_sel, y_test)

    prediction_date = X_test.index[0] + datetime.timedelta(days=1)
    next_day_pred = best_model.predict(X_test_sel.iloc[0:1])[0]
    print(
        f"Predicted GGAL.BA Open for {prediction_date.strftime('%Y-%m-%d')}: {next_day_pred:.2f}"
    )
    print(
        f"Actual GGAL.BA Open for {prediction_date.strftime('%Y-%m-%d')}: {y_test.iloc[0]:.2f}"
    )

    plot_predictions(y_test, y_pred)


if __name__ == "__main__":
    main()
