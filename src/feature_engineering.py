import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    return df

def create_time_features(df):
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_of_week'] = df['date'].dt.dayofweek
    df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    return df

def create_lag_features(df, target_column):
    df['lag_1'] = df[target_column].shift(1)
    df['lag_7'] = df[target_column].shift(7)
    df['rolling_mean_7'] = df[target_column].shift(1).rolling(7).mean()
    df['rolling_mean_30'] = df[target_column].shift(1).rolling(30).mean()
    df = df.dropna()
    return df

def prepare_data(filepath, target_column='sales'):
    df = load_data(filepath)
    df = create_time_features(df)
    df = create_lag_features(df, target_column)
    return df