import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

# Logistic map function
def logistic_map(a, x):
    return a * x * (1 - x)

# Generate bifurcation diagram data
def generate_bifurcation_data(a_values, iterations, last):
    x = 1e-5 * np.ones_like(a_values)
    bifurcation_data = []
    for i in range(iterations):
        x = logistic_map(a_values, x)
        bifurcation_data.append((a_values, x))  # Store all iterations
    return np.array(bifurcation_data)

# Train neural network to predict the logistic map
def train_neural_network(a_values, bifurcation_data):
    # Normalize a_values to the range [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    a_values_normalized = scaler.fit_transform(a_values.reshape(-1, 1)).flatten()

    # Take the average of the last `last` iterations for each `a_value`
    y = np.mean([data[1] for data in bifurcation_data], axis=0)
    
    # Normalize y (output of logistic map)
    y_min, y_max = 0, 1  # The logistic map output is in [0, 1]
    y_scaled = (y - y_min) / (y_max - y_min)
    
    # Train the neural network
    model = MLPRegressor(hidden_layer_sizes=(100,), max_iter=500)
    model.fit(a_values_normalized.reshape(-1, 1), y_scaled)
    return model, scaler, y_min, y_max

# Generate data for the bifurcation diagram
a_values = np.linspace(0, 4.0, 1000)
iterations = 1000
last = 100  # How many iterations to plot (after skipping transients)

bifurcation_data = generate_bifurcation_data(a_values, iterations, last)

# Visualize all iterations (including transients)
plt.figure(figsize=(12, 8))
for data in bifurcation_data:
    plt.plot(data[0], data[1], ',k', alpha=0.05)  # Small black dots for all iterations
plt.title("Bifurcation diagram of the logistic map (All iterations)")
plt.xlabel("a")
plt.ylabel("x")
plt.grid(True)
plt.show()

# Visualize only the last `last` iterations (steady-state behavior)
plt.figure(figsize=(12, 8))
for data in bifurcation_data[-last:]:
    plt.plot(data[0], data[1], ',k', alpha=0.25)
plt.title("Bifurcation diagram of the logistic map (Last 100 iterations)")
plt.xlabel("a")
plt.ylabel("x")
plt.grid(True)
plt.show()

# Train neural network and predict values
model, scaler, y_min, y_max = train_neural_network(a_values, bifurcation_data)

# Predict the bifurcation diagram using the neural network
a_values_normalized = scaler.transform(a_values.reshape(-1, 1))
predicted_values_scaled = model.predict(a_values_normalized)

# Rescale predictions back to the original range [0, 1]
predicted_values_rescaled = predicted_values_scaled * (y_max - y_min) + y_min

# Visualize the predicted bifurcation diagram
plt.figure(figsize=(12, 8))
plt.plot(a_values, predicted_values_rescaled, ',r', alpha=0.25)  # Red dots for predicted data
plt.title("Predicted Bifurcation diagram of the logistic map")
plt.xlabel("a")
plt.ylabel("x")
plt.grid(True)
plt.show()
