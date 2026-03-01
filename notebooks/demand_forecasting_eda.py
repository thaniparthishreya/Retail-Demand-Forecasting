import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("ggplot")

df = pd.read_csv("data/train.csv")

df['date'] = pd.to_datetime(df['date'])

df = df.sort_values('date')

print("Dataset Shape:", df.shape)
df.head()

print("\nData Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

plt.figure(figsize=(14,5))
df.groupby('date')['sales'].sum().plot()
plt.title("Total Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.show()

df['day_of_week'] = df['date'].dt.dayofweek
plt.figure(figsize=(8,4))
df.groupby('day_of_week')['sales'].mean().plot(kind='bar')
plt.title("Average Sales by Day of Week (0=Monday)")
plt.xlabel("Day of Week")
plt.ylabel("Average Sales")
plt.show()

df['month'] = df['date'].dt.month
plt.figure(figsize=(8,4))
df.groupby('month')['sales'].mean().plot(kind='bar')
plt.title("Average Sales by Month")
plt.xlabel("Month")
plt.ylabel("Average Sales")
plt.show()

plt.figure(figsize=(8,4))
sns.histplot(df['sales'], bins=50, kde=True)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.show()

df['lag_1'] = df['sales'].shift(1)
df['lag_7'] = df['sales'].shift(7)
df['rolling_mean_7'] = df['sales'].shift(1).rolling(7).mean()
df['rolling_mean_30'] = df['sales'].shift(1).rolling(30).mean()

plt.figure(figsize=(14,5))
plt.plot(df['date'], df['sales'], label='Actual Sales')
plt.plot(df['date'], df['rolling_mean_7'], label='7-Day Rolling Mean')
plt.legend()
plt.title("Actual Sales vs 7-Day Rolling Average")
plt.show()

df_corr = df[['sales','lag_1','lag_7','rolling_mean_7','rolling_mean_30']].dropna()
plt.figure(figsize=(8,6))
sns.heatmap(df_corr.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Between Sales & Lag Features")
plt.show()
