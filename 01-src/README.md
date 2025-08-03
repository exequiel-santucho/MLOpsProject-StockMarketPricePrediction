# Stock Market Price Prediction: GGAL.BA

This project aims to predict the opening price of Grupo Financiero Galicia (GGAL.BA) stock on the Buenos Aires Stock Exchange.

## Machine Learning Model

The project uses an **XGBoost Regressor**, a powerful gradient boosting algorithm, to predict the stock price. The model is trained on historical data and uses a variety of features to make its predictions.

### Hyperparameter Tuning

To optimize the model's performance, `RandomizedSearchCV` is used to find the best hyperparameters. This involves searching through a predefined grid of hyperparameters and selecting the combination that results in the lowest error.

### Feature Selection

The model is initially trained to determine the importance of each feature. The top 15 most important features are then selected for the final model. This helps to reduce noise and improve the model's accuracy.

## Feature Analysis

The model uses a wide range of features, including:

- **Basic Market Data:** Open, High, Low, Close, Adjusted Close, and Volume for GGAL.BA and its ADR (GGAL).
- **Derived Features:**
  - **Contado con Liquidación (CCL):** An implicit exchange rate calculated from the ratio of the GGAL.BA and GGAL ADR prices.
  - **Returns:** Daily percentage change in the stock price.
- **Technical Indicators:**
  - **Moving Averages (MA):** 10, 25, and 200-day moving averages.
  - **Stochastic RSI (StochRSI):** A momentum indicator.
  - **Moving Average Convergence Divergence (MACD):** A trend-following momentum indicator.
- **Candlestick Patterns:**
  - **Range:** The difference between the high and low prices.
  - **Body:** The difference between the open and close prices.
  - **Shadows:** The wicks of the candlestick, representing the price extremes of the day.

## Results

The model is evaluated using the following metrics:

- **Mean Absolute Error (MAE):** The average absolute difference between the predicted and actual prices.
- **Root Mean Squared Error (RMSE):** The square root of the average of the squared differences between the predicted and actual prices.

The project also includes a visualization that plots the actual vs. predicted prices, providing a clear view of the model's performance.

## How to Run

1. **Install Dependencies:**
   
   ```bash
   pip install yfinance pandas numpy matplotlib seaborn scikit-learn xgboost
   ```

2. **Run the script:**
   
   ```bash
   python predict_ggal_price_v1.py
   ```
