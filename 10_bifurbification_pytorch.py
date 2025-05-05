import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Logistic map function
def logistic_map(a, x):
    return a * x * (1 - x)

# Generate training data: (a, x_n) → x_{n+1}
def generate_training_data(a_values, iterations):
    X = []
    y = []
    for a in a_values:
        x = np.random.rand()
        for _ in range(iterations):
            x_next = logistic_map(a, x)
            X.append([a, x])
            y.append(x_next)
            x = x_next
    return np.array(X), np.array(y)

# Define neural network in PyTorch
class LogisticNet(nn.Module):
    def __init__(self):
        super(LogisticNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 50),
            nn.ReLU(),
            nn.Linear(50, 1)
        )

    def forward(self, x):
        return self.net(x)

# Train the model
def train_predictor(X, y, epochs=30, batch_size=512, lr=0.01):
    scaler_X = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = LogisticNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

    return model.eval(), scaler_X

start_x = 0
end_x = 4
steps = 200

# Predict and draw during prediction
def predict_bifurcation_live_plot(model, scaler_X, a_values, x0, steps, last):
    data = []
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title("Predicted Bifurcation Diagram (Live Plot) (PyTorch)")
    ax.set_xlabel("a")
    ax.set_ylabel("x")
    ax.set_xlim(start_x, end_x)
    ax.set_ylim(0, 1)
    ax.grid(True)

    for a in a_values:
        x = x0
        for i in range(steps):
            input_np = scaler_X.transform([[a, x]])
            input_tensor = torch.tensor(input_np, dtype=torch.float32).to(device)
            x = model(input_tensor).item()
            if i >= steps - last:
                data.append([a,x])

        current_data = np.array(data)
        # plt.clf()
        plt.scatter(current_data[:, 0], current_data[:, 1], s=2, color="red")
        plt.pause(0.0001)
        print(a)
        data = []

# Main
a_values = np.linspace(start_x, end_x, 600)
X_train, y_train = generate_training_data(np.linspace(start_x, end_x, steps), iterations=300)
model, scaler_X = train_predictor(X_train, y_train)
predict_bifurcation_live_plot(model, scaler_X, a_values, x0=0.2, steps=200, last=100)
