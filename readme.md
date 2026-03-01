# Retail Demand Forecasting using Machine Learning

## Project Overview

This project builds a machine learning pipeline to forecast retail sales using historical time-series data.  
The goal is to predict daily sales and compare a baseline lag model against an advanced XGBoost model.

The XGBoost model achieved a **36.6% reduction in RMSE** compared to the baseline model.

---

## Dataset

Dataset Source: Kaggle - Store Sales Time Series Forecasting

Data includes:
- Date
- Store ID
- Item ID
- Sales (target variable)

---

## Project Structure

```
demand-forecasting/
│
├── data/
│   └── train.csv
│
├── notebooks/
│   └── demand_forecasting_eda.ipynb
│
├── src/
│   ├── feature_engineering.py
│   ├── train_model.py
│
├── README.md
└── requirements.txt
```

---

## Feature Engineering

The following time-series features were created:

- Year
- Month
- Day
- Day of week
- Lag-1 sales
- Rolling mean features

Missing values created due to lagging were removed before training.

---

## Models Implemented

### 1️⃣ Baseline Model
- Uses Lag-1 sales as predictor
- Acts as naive forecasting benchmark

### 2️⃣ XGBoost Model
- Gradient boosting model
- Captures nonlinear relationships
- Learns temporal seasonality patterns

---

## Model Performance

| Model | MAE | RMSE |
|--------|--------|--------|
| Baseline (Lag-1) | 825.14 | 1961.48 |
| XGBoost | 575.85 | 1242.62 |

### Result:
XGBoost reduced RMSE by **36.6%**, demonstrating significant improvement over naive forecasting.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib

---

## Key Learnings

- Time-series feature engineering
- Lag-based forecasting
- Model benchmarking
- Evaluation using MAE & RMSE
- Structured ML project design

---

## Author

Shreya Thaniparthi  
