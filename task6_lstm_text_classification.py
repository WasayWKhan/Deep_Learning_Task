# Task 6: LSTM Text Classification (PyTorch)

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

# Sample Data
texts = ["good movie", "bad film", "great acting", "poor story"]
labels = [1, 0, 1, 0]

# Simple token mapping
vocab = {"good":1, "bad":2, "great":3, "poor":4, "movie":5, "film":6, "acting":7, "story":8}

def encode(text):
    return [vocab[word] for word in text.split()]

X = [encode(t) for t in texts]
y = torch.tensor(labels, dtype=torch.float32)

# Padding
max_len = 2
X = [seq + [0]*(max_len-len(seq)) for seq in X]
X = torch.tensor(X)

# Model
class TextLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 8)
        self.lstm = nn.LSTM(8, 16, batch_first=True)
        self.fc = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        out = self.fc(hidden[-1])
        return self.sigmoid(out)

model = TextLSTM()

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Training
for epoch in range(20):
    output = model(X).squeeze()
    loss = criterion(output, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Evaluation
preds = (model(X).detach().numpy() > 0.5).astype(int)
acc = accuracy_score(y.numpy(), preds)

print("Accuracy:", acc)
