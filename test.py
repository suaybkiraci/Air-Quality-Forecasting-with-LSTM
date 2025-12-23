import torch
import torch.nn as nn
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# load
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

scaler=joblib.load('scaler.save')

# hyperparameters
input_size = X_test.shape[2]  # 7 features
hidden_size = 64  # number of LSTM units
output_size = 1 # 1 target
num_layers = 2  # number of LSTM layers
dropout = 0.2  # dropout rate

# defining model
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers, dropout):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out
    
model = LSTMModel(input_size, hidden_size, output_size, num_layers, dropout)
model.load_state_dict(torch.load('lstm_model.pt'))
model.eval() # set the model to evaluation mode

with torch.no_grad():
    predictions = model(X_test)

y_pred = predictions.numpy()
y_true = y_test.numpy()

# Inverse Transfom
dummy_pred = np.zeros((len(y_pred), scaler.n_features_in_))
dummy_pred[:,0] = y_pred[:,0]

dummy_true = np.zeros((len(y_true), scaler.n_features_in_))
dummy_true[:,0] = y_true[:,0]

inv_y_pred = scaler.inverse_transform(dummy_pred)[:,0]
inv_y_true = scaler.inverse_transform(dummy_true)[:,0]

# Evaluation
plt.figure()
plt.plot(inv_y_true, label='True NO2', color='blue')
plt.plot(inv_y_pred, label='Predicted NO2', color='red', alpha=0.5)
plt.title('True vs Predicted NO2 Levels')
plt.xlabel('Time steps')
plt.ylabel('NO2 Levels')
plt.legend()
plt.show()

mae = mean_absolute_error(inv_y_true, inv_y_pred)
mse = mean_squared_error(inv_y_true, inv_y_pred)

print(f'Mean Absolute Error (MAE): {mae:.4f}')
print(f'Mean Squared Error (MSE): {mse:.4f}')