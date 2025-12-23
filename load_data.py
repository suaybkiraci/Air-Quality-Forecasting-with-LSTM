"""
Air Quality Forecasting with LSTM

Problem Definition:
    - The nitrogen dioxide in cities is a danger for human health.
    - Using (past temperature, humidity, Carbon monoxide ...) environmental factors, we forecast nitrogen dioxide level.
    - our problem is multivariate time series forecasting with LSTM.

Dataset: 
    - https://archive.ics.uci.edu/dataset/360/air+quality
    - time interval: yearly
    - Frequency: hourly

Tools:
    - pytorch, numpy, pandas, matplotlib, sklearn, fastapi,streamlit

Plan:
    - load_data.py: load data, missing value treatment, converting formats and visualization
    - preprocess.py: inup and output variables selection, missing data treatment with interpolation, normalization, sliding window, train-test split
    - train.py: LSTM model definition and training
    - test.py: model evaluation 
    - main.py: API and web app development with fastapi
    - app.py: web UI with streamlit

libraries:
pip install pandas numpy matplotlib seaborn scikit-learn torch fastapi uvicorn streamlit requests

"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df=pd.read_csv('AirQualityUCI.csv', sep=';', decimal=',',encoding='latin1')

# drop the last two columns which are empty
df.dropna(axis=1, how='all', inplace=True)

# Convert 'Date' and 'Time' to datetime
df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H.%M.%S', errors='coerce')

df.dropna(subset=['datetime'], inplace=True)

df.drop(['Date', 'Time'], axis=1, inplace=True)
df.set_index('datetime', inplace=True)

df.replace(-200, np.nan, inplace=True)

#to fill missing data with interpolation
df.interpolate(method='time', inplace=True)

# feature engineering
df['hour'] = df.index.hour
df['month'] = df.index.month

# input and target variables
selected_columns = ['NO2(GT)', 'T', 'RH', 'AH', 'CO(GT)', 'hour', 'month']
df = df[selected_columns]

# correlation matrix
plt.figure()
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# visualize NO2 levels over time
plt.figure(figsize=(15, 5))
df['NO2(GT)'].plot()
plt.title('NO2 Levels Over Time')
plt.xlabel('Time')
plt.ylabel('NO2 (GT)')
plt.show()

