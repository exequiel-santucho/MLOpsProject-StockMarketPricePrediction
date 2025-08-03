from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import yfinance as yf
from prefect import flow, serve, task
from prefect.server.schemas.schedules import IntervalSchedule
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBRegressor

# -------------------- CONFIGURATION --------------------
# Before run this script run in termunal: "prefect server start"

# To trigger a run for this flow, use the following command:
#         prefect deployment run 'ggal-price-prediction-deployment/ggal-price-prediction-deployment'


# MLflow configuration
EXPERIMENT_NAME = "ggal-xgboost-open-price"
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment(EXPERIMENT_NAME)
mlflow.xgboost.autolog(disable=True)


@task
def set_seed(seed=42):
    np.random.seed(seed)


@task
def download_data(start, end):
    ggal_ba = yf.download("GGAL.BA", start=start, end=end, auto_adjust=False)
    ggal_adr = yf.download("GGAL", start=start, end=end, auto_adjust=False)
    spy = yf.download("SPY", start=start, end=end, auto_adjust=False)
    merval = yf.download("^MERV", start=start, end=end, auto_adjust=False)
    return ggal_ba, ggal_adr, spy, merval


@task
def merge_data(ggal_ba, ggal_adr, spy, merval):
    data = pd.DataFrame(index=ggal_ba.index)
    data["GGAL_BA_Open"] = ggal_ba["Open"]
    data["GGAL_BA_AdjClose"] = ggal_ba["Adj Close"]
    data["GGAL_ADR_AdjClose"] = ggal_adr["Adj Close"]
    data["SPY_AdjClose"] = spy["Adj Close"]
    data["MERVAL_AdjClose"] = merval["Adj Close"]
    data = data.dropna()
    data["Target"] = data["GGAL_BA_Open"].shift(-1)
    return data.dropna()


@task
def add_moving_averages(df):
    df["GGAL_BA_Close_SMA_5"] = df["GGAL_BA_AdjClose"].rolling(window=5).mean()
    df["GGAL_ADR_Close_SMA_5"] = df["GGAL_ADR_AdjClose"].rolling(window=5).mean()
    return df.dropna()


@task
def add_technical_indicators(df, prefix, col):
    df[f"{prefix}_Returns"] = df[col].pct_change()
    df[f"{prefix}_Volatility_5"] = df[col].pct_change().rolling(5).std()
    df[f"{prefix}_Momentum_5"] = df[col] - df[col].shift(5)
    return df


@task
def add_candlestick_features(df):
    df["Price_Range"] = df["GGAL_BA_Open"] - df["GGAL_BA_AdjClose"]
    return df


@task
def train_model(X, y):
    model = XGBRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model


@task
def perform_hyperparameter_search(X, y):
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
    search.fit(X, y)
    return search.best_estimator_


@task
def train_and_log_model(
    X_train, y_train, X_val, y_val, X_test, y_test, top_features, params
):
    with mlflow.start_run():
        mlflow.log_params(params)
        model = XGBRegressor(**params)
        model.fit(X_train[top_features], y_train)
        val_rmse = np.sqrt(
            mean_squared_error(y_val, model.predict(X_val[top_features]))
        )
        test_rmse = np.sqrt(
            mean_squared_error(y_test, model.predict(X_test[top_features]))
        )
        mlflow.log_metric("val_rmse", val_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.xgboost.log_model(model, artifact_path="model")
        return model, test_rmse


@task
def plot_predictions(y_true, y_pred):
    plt.figure(figsize=(10, 5))
    plt.plot(y_true.index, y_true.values, label="Actual")
    plt.plot(y_true.index, y_pred, label="Predicted")
    plt.title("Actual vs Predicted GGAL.BA Open Prices")
    plt.xlabel("Date")
    plt.ylabel("Open Price")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    # plt.show()
    plt.savefig("ggal_ba_prediction_plot.png")
    plt.close()


@flow(name="ggal-price-prediction-deployment")
def main_flow():
    print("Running model at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    #
    set_seed()
    end = pd.to_datetime("2025-07-25")
    years = 8
    start = end - timedelta(days=365 * years)
    ggal_ba, ggal_adr, spy, merval = download_data(start, end)
    df = merge_data(ggal_ba, ggal_adr, spy, merval)
    df = add_moving_averages(df)
    df = add_technical_indicators(df, "GGAL_BA", "GGAL_BA_AdjClose")
    df = add_technical_indicators(df, "GGAL_ADR", "GGAL_ADR_AdjClose")
    df = add_candlestick_features(df)

    features = df.drop(columns=["Target"])
    target = df["Target"]
    test_size_days = 30
    X_trainval, X_test = (
        features.iloc[:-test_size_days],
        features.iloc[-test_size_days:],
    )
    y_trainval, y_test = target.iloc[:-test_size_days], target.iloc[-test_size_days:]
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, random_state=42
    )

    initial_model = train_model(X_train, y_train)
    importance = pd.Series(
        initial_model.feature_importances_, index=features.columns
    ).sort_values(ascending=False)
    top_features = importance.head(15).index

    best_model = perform_hyperparameter_search(X_train[top_features], y_train)
    best_params = best_model.get_params()

    final_model, test_rmse = train_and_log_model(
        X_train, y_train, X_val, y_val, X_test, y_test, top_features, best_params
    )

    prediction_date = X_test.index[0] + timedelta(days=1)
    next_day_pred = final_model.predict(X_test[top_features].iloc[0:1])[0]
    print(
        f"Predicted GGAL.BA Open for {prediction_date.strftime('%Y-%m-%d')}: {next_day_pred:.2f}"
    )
    print(
        f"Actual GGAL.BA Open for {prediction_date.strftime('%Y-%m-%d')}: {y_test.iloc[0]:.2f}"
    )

    y_pred = final_model.predict(X_test[top_features])
    plot_predictions(y_test, y_pred)

    with open("ggal_ba_predictions.txt", "a") as f:
        f.write(
            f"Predicted GGAL.BA Open for {prediction_date.strftime('%Y-%m-%d')}: {next_day_pred:.2f}\n"
        )
        f.write(
            f"Actual GGAL.BA Open for {prediction_date.strftime('%Y-%m-%d')}: {y_test.iloc[0]:.2f}\n"
        )
        f.write("\n")


# -------------------- RUNNING THE FLOW --------------------
if __name__ == "__main__":
    # Deploy the flow with a cron schedule to run every Friday at 17:30 ART
    main_flow.serve(
        name="ggal-price-prediction-deployment",
        cron="30 17 * * 5",
    )
    # main_flow()
