import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

df=pd.read_csv('AirQualityUCI.csv', sep=';', decimal=',',encoding='latin1')
df.dropna(axis=1, how='all', inplace=True)
df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H.%M.%S', errors='coerce')
df.dropna(subset=['datetime'], inplace=True)
df.drop(['Date', 'Time'], axis=1, inplace=True)
df.set_index('datetime', inplace=True)
df.replace(-200, np.nan, inplace=True)
df.interpolate(method='time', inplace=True)
df['hour'] = df.index.hour
df['month'] = df.index.month
selected_columns = ['NO2(GT)', 'T', 'RH', 'AH', 'CO(GT)', 'hour', 'month']
df = df[selected_columns]
df.dropna(inplace=True)

# Normalization
scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df)
joblib.dump(scaler, 'scaler.save')

# sliding window

def create_sliding_window(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        seq_x = data[i:i + window_size]
        seq_y = data[i + window_size][0]
        X.append(seq_x)
        y.append(seq_y)
    return np.array(X), np.array(y)

WINDOW_SIZE = 72 # 3 day
X, y = create_sliding_window(df_scaled, WINDOW_SIZE)
print(f'Shape of X: {X.shape}, Shape of y: {y.shape}')

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)
