import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# load
X = np.load('X_train.npy')
y = np.load('y_train.npy')

# convert to tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# hyperparameters
input_size = X.shape[2]  # 7 features
hidden_size = 64  # number of LSTM units
output_size = 1  # 1 target
num_layers = 2  # number of LSTM layers
dropout = 0.2  # dropout rate
epochs = 100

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

# loss and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# training loop
losses = []

for epoch in range(epochs):
    model.train()
    output = model(X)
    loss = criterion(output, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

plt.figure()
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.show()

torch.save(model.state_dict(), 'lstm_model.pt')