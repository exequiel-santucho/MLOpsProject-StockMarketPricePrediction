# Project: GGAL Stock Price Prediction

## Problem Description

This project aims to predict the next day's opening price for the Grupo Financiero Galicia (GGAL.BA) stock, which is traded on the Buenos Aires Stock Exchange. The prediction is based on historical daily stock market data obtained from Yahoo Finance, covering a period of 5 to 10 years. The goal is to create a reliable model that can forecast future stock prices, providing valuable insights for investment decisions. For further details see [here](./01-src/README.md).

## Technologies Used

- **MLflow**: For experiment tracking and model registry.
- **Prefect**: For workflow orchestration.
- **Docker**: For containerizing the application for deployment.
- **Python**: The core programming language for data analysis and model development.
- **Scikit-learn**: For building the machine learning model.
- **Yahoo Finance API**: As the data source for historical stock prices.

## MLOps Lifecycle

### Experiment Tracking and Model Registry

We use MLflow to track our machine learning experiments, including parameters, metrics, and artifacts for each run. This allows us to compare different models and identify the best-performing ones. The MLflow Model Registry is also used to manage the lifecycle of our models, from staging to production.

**MLflow Tracking UI**
![MLflow Tracking](02-img/mlflow_tracking.PNG)

**MLflow Model Registry**
![MLflow Model Registry](02-img/mlflow_model_registry.PNG)

### Workflow Orchestration

The entire machine learning pipeline, from data ingestion to model training and prediction, is orchestrated using Prefect. This ensures that our workflows are reliable, repeatable, and easy to manage. We have a fully deployed workflow that can be triggered on a schedule or manually.

**Prefect Deployment**
![Prefect Deployment](02-img/prefect_deployment.PNG)

**Prefect Run Example**
![Prefect Run Example](02-img/prefect_run_example.PNG)

### Model Deployment

The model deployment is containerized using Docker, which encapsulates the application and its dependencies. This makes it easy to deploy the model consistently across different environments, whether on-premises or in the cloud. The `Dockerfile` in the `05-deployment` directory contains the instructions for building the Docker image.

### Model Monitoring

We have implemented basic model monitoring to track the performance of our model over time. This includes generating plots that compare the model's predictions against the actual stock prices. This allows us to visually inspect the model's accuracy and detect any performance degradation.

**Prediction vs. Actual Plot**
![Prediction vs. Actual](02-img/plot_pred_vs_actual.png)

## Code Quality

To ensure high-quality code, we use a combination of tools to enforce coding standards and best practices. This helps maintain a clean, readable, and error-free codebase.

### Tools Used

- **pylint**: A static code analyzer that checks for errors, enforces a coding standard, and looks for code smells.
- **black**: A code formatter that automatically formats Python code to follow the PEP 8 style guide.
- **isort**: A utility to sort imports automatically.
- **make**: A build automation tool used to run formatting and linting commands with simple, memorable commands.

### How to Use

1. **Install development dependencies:**
   
   ```bash
   pip install -r requirements-dev.txt
   ```

2. **Format the code:**
   
   ```bash
   make format
   ```

3. **Lint the code:**
   
   ```bash
   make lint
   ```

## Reproducibility

To ensure that the project is fully reproducible, we have included `requirements.txt` files in each relevant directory, specifying the exact versions of all dependencies.

### How to Run the Project

1. **Clone the repository:**
   
   ```bash
   git clone <repository-url>
   cd project-stock-market-price-prediction
   ```

2. **Install dependencies for each module:**
   
   - **Experiment Tracking:**
     
     ```bash
     cd 03-experiment-tracking
     pip install -r requirements.txt
     ```
   
   - **Workflow Orchestration:**
     
     ```bash
     cd 04-orchestration
     pip install -r requirements.txt
     ```
   
   - **Deployment:**
     
     ```bash
     cd 05-deployment
     pip install -r requirements.txt
     ```

3. **Run the desired script:**
   
   - For example, to run the MLflow experiment tracking script:
     
     ```bash
     cd 03-experiment-tracking
     python predict_ggal_price_mlflow.py
     ```

## Directory Structure

- `00-notebook`: Contains Jupyter notebooks for initial data exploration and analysis.
- `01-src`: Contains the source code for the prediction models.
- `02-img`: Contains images and figures used in the documentation.
- `03-experiment-tracking`: Contains scripts and configurations for MLflow.
- `04-orchestration`: Contains scripts and configurations for Prefect.
- `05-deployment`: Contains the Dockerfile and other files for deployment.

# 
