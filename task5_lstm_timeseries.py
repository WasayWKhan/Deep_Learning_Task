# Task 5: LSTM Time Series Prediction (PyTorch)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. Create Sample Dataset (Time Series)
data = np.sin(np.linspace(0, 100, 500))  # sine wave dataset
df = pd.DataFrame(data, columns=["value"])

# 2. Normalize Data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)

# 3. Create Sequences
def create_sequences(data, seq_length=10):
    X, y = [], []
    for i in range(len(data)-seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

seq_length = 10
X, y = create_sequences(scaled_data, seq_length)

# 4. Train-Test Split (80-20)
train_size = int(len(X)*0.8)

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 5. Convert to Tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# DataLoader
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16)

# 6. Build LSTM Model
class LSTMModel(nn.Module):
    def __init__(self):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=50, batch_first=True)
        self.fc = nn.Linear(50, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

model = LSTMModel()

# 7. Train Model
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 20
losses = []

for epoch in range(epochs):
    for xb, yb in train_loader:
        output = model(xb)
        loss = criterion(output, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    losses.append(loss.item())
    print(f"Epoch {epoch+1}, Loss: {loss.item()}")

# 8. Evaluation
model.eval()
predictions = model(X_test).detach().numpy()

mse = mean_squared_error(y_test.numpy(), predictions)
rmse = np.sqrt(mse)

print("\nMSE:", mse)
print("RMSE:", rmse)

# 9. Visualization

# Loss Curve
plt.plot(losses)
plt.title("Training Loss")
plt.show()

# Predictions vs Actual
plt.plot(y_test.numpy(), label="Actual")
plt.plot(predictions, label="Predicted")
plt.legend()
plt.title("Actual vs Predicted")
plt.show()

# 10. Hyperparameter Tuning (Simple Experiment)

print("\n=== Hyperparameter Tuning ===")

for hidden_size in [20, 50, 100]:
    model = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
    fc = nn.Linear(hidden_size, 1)

    # Forward pass test
    out, _ = model(X_train)
    out = fc(out[:, -1, :])

    loss = criterion(out, y_train)

    print(f"Hidden Size: {hidden_size}, Loss: {loss.item()}")
