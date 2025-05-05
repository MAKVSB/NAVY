import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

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

# Train neural network to predict x_{n+1} from (a, x_n)
def train_predictor(X, y):
    scaler_X = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(X)
    model = MLPRegressor(hidden_layer_sizes=(50,), max_iter=500)
    model.fit(X_scaled, y)
    return model, scaler_X

start_x = 0
end_x = 4
steps = 200

# Predict bifurcation and draw during prediction
def predict_bifurcation_live_plot(model, scaler_X, a_values, x0, steps, last):
    data = []
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title("Predicted Bifurcation Diagram (Live Plot)")
    ax.set_xlabel("a")
    ax.set_ylabel("x")
    ax.set_xlim(start_x, end_x)
    ax.set_ylim(0, 1)
    ax.grid(True)

    for a in a_values:
        x = x0
        for i in range(steps):
            input_scaled = scaler_X.transform([[a, x]])
            x = model.predict(input_scaled)[0]
            if i >= steps - last:
                data.append([a,x])

        current_data = np.array(data)
        plt.clf()
        plt.scatter(current_data[:, 0], current_data[:, 1], s=2, color="red")
        plt.pause(0.0001)

# Main
a_values = np.linspace(start_x, end_x, 600)
X_train, y_train = generate_training_data(np.linspace(start_x, end_x, steps), iterations=300)
model, scaler_X = train_predictor(X_train, y_train)
predict_bifurcation_live_plot(model, scaler_X, a_values, x0=0.2, steps=1000, last=100)
