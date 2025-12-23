from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn as nn
import numpy as np
import joblib

app = FastAPI(
    title="Air Quality Prediction API",
    description="An API to predict NO2 levels using a pre-trained LSTM model.",
)

# Load the scaler and model at startup
scaler = joblib.load('scaler.save')
input_size = scaler.n_features_in_

# hyperparameters
hidden_size = 64
num_layers = 2
dropout = 0.2
output_size = 1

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
model.eval()

# Define request body
class SequenceInput(BaseModel):
    sequence: list[list[float]]  # 2D list: 72 time steps x 7 features

@app.post("/predict")
def predict(data: SequenceInput):

    seq = data.sequence

    if len(seq) != 72 or len(seq[0]) != input_size:
        raise HTTPException(status_code=400, detail="Input sequence must be of shape (72x7)")
    
    try:
        X= np.array(seq).reshape(1, 72, input_size)
        X_tensor = torch.tensor(X, dtype=torch.float32)

        with torch.no_grad():
            prediction = model(X_tensor)[0][0]
        
        # Inverse Transform
        dummy=np.zeros((1, scaler.n_features_in_))
        dummy[0,0]=prediction
        inv_pred = scaler.inverse_transform(dummy)[0,0]

        return {"predicted_NO2": inv_pred.item()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))