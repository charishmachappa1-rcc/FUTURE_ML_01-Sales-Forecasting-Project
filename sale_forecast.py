import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import os

print("Current Folder:", os.getcwd())
print("Files:", os.listdir())

# Load data
df = pd.read_csv("sales_data.csv")

# Convert Date
df['Date'] = pd.to_datetime(df['Date'],format='%d-%m-%Y')

# Feature Engineering
df['Month'] = np.arange(len(df))

# Train Model
X = df[['Month']]
y = df['Sales']

model = LinearRegression()
model.fit(X, y)

# Predict next 6 months
future_months = np.arange(len(df), len(df)+6).reshape(-1,1)
predictions = model.predict(future_months)

future_dates = pd.date_range(
    start=df['Date'].max(),
    periods=7,
    freq='ME'
)[1:]

forecast = pd.DataFrame({
    'Date': future_dates,
    'Predicted_Sales': predictions
})

print(forecast)

# Plot
plt.figure(figsize=(10,5))
plt.plot(df['Date'], df['Sales'],
         marker='o', label='Historical Sales')

plt.plot(forecast['Date'],
         forecast['Predicted_Sales'],
         marker='o',
         linestyle='--',
         label='Forecast')

plt.title('Sales Forecasting')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.grid(True)
plt.show()
