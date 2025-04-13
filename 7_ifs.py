import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
import tkinter as tk
from tkinter import ttk

# Define both models
models = {
    "model1": {
        "probabilities": [0.25, 0.25, 0.25, 0.25],
        "expressions": [
            (
                np.array([
                    [0.00, 0.00, 0.01],
                    [0.00, 0.26, 0.00],
                    [0.00, 0.00, 0.05]
                ]),
                np.array([0.00, 0.00, 0.00])
            ),
            (
                np.array([
                    [0.20, -0.26, -0.01],
                    [0.23,  0.22, -0.07],
                    [0.07,  0.00,  0.24]
                ]),
                np.array([0.00, 0.80, 0.00])
            ),
            (
                np.array([
                    [-0.25, 0.28, 0.01],
                    [ 0.26, 0.24, -0.07],
                    [ 0.07, 0.00, 0.24]
                ]),
                np.array([0.00, 0.22, 0.00])
            ),
            (
                np.array([
                    [ 0.85, 0.04, -0.01],
                    [-0.04, 0.85,  0.09],
                    [ 0.00, 0.08,  0.84]
                ]),
                np.array([0.00, 0.80, 0.00])
            ),
        ]
    },
    "model2": {
        "probabilities": [0.25, 0.25, 0.25, 0.25],
        "expressions": [
            (
                np.array([
                    [0.05, 0.00, 0.00],
                    [0.00, 0.60, 0.00],
                    [0.00, 0.00, 0.05]
                ]),
                np.array([0.00, 0.00, 0.00])
            ),
            (
                np.array([
                    [ 0.45, -0.22,  0.22],
                    [ 0.22,  0.45,  0.22],
                    [-0.22,  0.22, -0.45]
                ]),
                np.array([0.00, 1.00, 0.00])
            ),
            (
                np.array([
                    [-0.45,  0.22, -0.22],
                    [ 0.22,  0.45,  0.22],
                    [ 0.22, -0.22,  0.45]
                ]),
                np.array([0.00, 1.25, 0.00])
            ),
            (
                np.array([
                    [ 0.49, -0.08,  0.08],
                    [ 0.08,  0.49,  0.08],
                    [ 0.08, -0.08,  0.49]
                ]),
                np.array([0.00, 2.00, 0.00])
            ),
        ]
    }
}

def generate_ifs(model_key):
    # How many points to generate
    n_points = 50000

    # Stating points
    point = np.array([0.0, 0.0, 0.0])
    xs, ys, zs = [], [], []

    # For each point
    for _ in range(n_points):
        # Pick random expression
        A, t = random.choices(models[model_key]["expressions"], weights=models[model_key]["probabilities"])[0]
        # Apply expression
        point = A @ point + t
        # Append to list of drawing points
        xs.append(point[0])
        ys.append(point[1])
        zs.append(point[2])

    # Plotting
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(xs, ys, zs, s=0.1, color='purple')
    ax.set_title(f"IFS 3D Fractal - {model_key}")
    plt.show()

# GUI setup
root = tk.Tk()
root.title("IFS Fractal Generator")

frame = ttk.Frame(root, padding=20)
frame.pack()

label = ttk.Label(frame, text="Choose a fractal model to generate:")
label.pack(pady=(0, 10))

button1 = ttk.Button(frame, text="Generate Model 1", command=lambda: generate_ifs("model1"))
button1.pack(pady=5)

button2 = ttk.Button(frame, text="Generate Model 2", command=lambda: generate_ifs("model2"))
button2.pack(pady=5)

root.mainloop()
