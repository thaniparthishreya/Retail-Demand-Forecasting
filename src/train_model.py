import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from feature_engineering import prepare_data

def train_test_split_time(df, split_date="2017-01-01"):
    train = df[df['date'] < split_date]
    test = df[df['date'] >= split_date]
    return train, test

def evaluate(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{model_name}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print("-" * 30)

def main():
    df = prepare_data("data/train.csv", target_column="sales")
    train, test = train_test_split_time(df)
    features = [
        'year', 'month', 'day', 'day_of_week',
        'week_of_year', 'is_weekend',
        'lag_1', 'lag_7', 'rolling_mean_7', 'rolling_mean_30'
    ]
    X_train = train[features]
    y_train = train['sales']
    X_test = test[features]
    y_test = test['sales']

    baseline_pred = test['lag_1']
    evaluate(y_test, baseline_pred, "Baseline Model")

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    evaluate(y_test, predictions, "XGBoost Model")

    print("Training complete.")

if __name__ == "__main__":
    main()
