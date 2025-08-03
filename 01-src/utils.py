"""
Utility functions for the GGAL stock price prediction project.
"""

import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor


def set_seed(seed=42):
    """Sets the random seed for reproducibility."""
    np.random.seed(seed)


def download_data(start_date, end_date):
    """Downloads stock market data from Yahoo Finance."""
    ggal_ba = yf.download("GGAL.BA", start=start_date, end=end_date, auto_adjust=False)
    ggal_adr = yf.download("GGAL", start=start_date, end=end_date, auto_adjust=False)
    spy = yf.download("SPY", start=start_date, end=end_date, auto_adjust=False)
    merval = yf.download("^MERV", start=start_date, end=end_date, auto_adjust=False)
    return ggal_ba, ggal_adr, spy, merval


def merge_data(ggal_ba, ggal_adr, spy, merval):
    """Merges the downloaded data into a single DataFrame."""
    data = pd.DataFrame(index=ggal_ba.index)
    data["GGAL_BA_Open"] = ggal_ba["Open"]
    data["GGAL_BA_AdjClose"] = ggal_ba["Adj Close"]
    data["GGAL_ADR_AdjClose"] = ggal_adr["Adj Close"]
    data["SPY_AdjClose"] = spy["Adj Close"]
    data["MERVAL_AdjClose"] = merval["Adj Close"]
    data = data.dropna()
    data["Target"] = data["GGAL_BA_Open"].shift(-1)
    data = data.dropna()
    return data


def add_moving_averages(data_frame):
    """Adds moving averages to the DataFrame."""
    data_frame["GGAL_BA_Close_SMA_5"] = (
        data_frame["GGAL_BA_AdjClose"].rolling(window=5).mean()
    )
    data_frame["GGAL_ADR_Close_SMA_5"] = (
        data_frame["GGAL_ADR_AdjClose"].rolling(window=5).mean()
    )
    return data_frame.dropna()


def add_technical_indicators(data_frame, prefix, col):
    """Adds technical indicators to the DataFrame."""
    data_frame[f"{prefix}_Returns"] = data_frame[col].pct_change()
    data_frame[f"{prefix}_Volatility_5"] = data_frame[col].pct_change().rolling(5).std()
    data_frame[f"{prefix}_Momentum_5"] = data_frame[col] - data_frame[col].shift(5)
    return data_frame


def add_candlestick_features(data_frame):
    """Adds candlestick features to the DataFrame."""
    data_frame["Price_Range"] = (
        data_frame["GGAL_BA_Open"] - data_frame["GGAL_BA_AdjClose"]
    )
    return data_frame


def root_mean_squared_error(y_true, y_pred):
    """Calculates the root mean squared error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def train_initial_model(x_data, y_data):
    """Trains an initial XGBoost model."""
    model = XGBRegressor(n_estimators=100, random_state=42)
    model.fit(x_data, y_data)
    return model


def perform_hyperparameter_search(x_data, y_data):
    """Performs hyperparameter search using RandomizedSearchCV."""
    param_dist = {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }
    model = XGBRegressor(random_state=42)
    search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=10,
        cv=3,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(x_data, y_data)
    return search.best_estimator_


def plot_predictions(y_true, y_pred, output_path="predictions.png"):
    """Plots actual vs. predicted values and saves the plot."""
    plt.figure(figsize=(10, 5))
    plt.plot(y_true.index, y_true.values, label="Actual")
    plt.plot(y_true.index, y_pred, label="Predicted")
    plt.title("Actual vs Predicted GGAL.BA Open Prices")
    plt.xlabel("Date")
    plt.ylabel("Open Price")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def train_and_log_model(datasets, top_features, params):
    """Trains, logs, and registers the model with MLflow."""
    x_train, y_train = datasets["train"]
    x_val, y_val = datasets["val"]
    x_test, y_test = datasets["test"]

    with mlflow.start_run():
        mlflow.log_params(params)

        model = XGBRegressor(**params)
        model.fit(x_train[top_features], y_train)

        val_rmse = root_mean_squared_error(y_val, model.predict(x_val[top_features]))
        test_rmse = root_mean_squared_error(y_test, model.predict(x_test[top_features]))

        mlflow.log_metric("val_rmse", val_rmse)
        mlflow.log_metric("test_rmse", test_rmse)

        mlflow.xgboost.log_model(model, artifact_path="model")
        return model, test_rmse
