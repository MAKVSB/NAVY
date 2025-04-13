import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import colorchooser
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Store generated terrains and color
terrain_data = []
last_terrain = None

def midpoint_displacement(points, roughness, displacement, iterations, current_iteration=0, min_displacement=1.0):
    """
    Recursively generate terrain using midpoint displacement.
    Stop after a fixed number of iterations (recursions).
    """
    new_points = [points[0]]
    
    for i in range(len(points) - 1):
        # Find the middle point
        mid_x = (points[i][0] + points[i + 1][0]) / 2
        mid_y = (points[i][1] + points[i + 1][1]) / 2
        # Add displacement
        mid_y += np.random.uniform(-displacement, displacement)
        # Append new middle and right side
        new_points.append((mid_x, mid_y))
        new_points.append(points[i + 1])
    
    # Check if the recursion should continue
    if current_iteration < iterations:
        # Recursively call with updated parameters
        return midpoint_displacement(new_points, roughness, displacement * roughness, iterations, current_iteration + 1, min_displacement)
    else:
        return new_points

def generate_terrain(iterations, roughness, displacement, width, left_height, right_height):
    """
    Generate terrain using midpoint displacement.
    Uses 'iterations' to control the recursion depth.
    """
    points = [(0, left_height), (width, right_height)]  # Set left and right heights
    terrain = midpoint_displacement(points, roughness, displacement, iterations)
    
    x_vals, y_vals = zip(*terrain)
    
    return x_vals, y_vals

def draw_terrain():
    global ax
    global last_terrain
    ax.clear()
    
    # Draw additional terrains
    for terrain in terrain_data:
        x_vals, y_vals, color = terrain
        # ax.plot(x_vals, y_vals, color=color)
        ax.fill_between(x_vals, 0, y_vals, color=color)

    # Get data for generating terrain
    iterations = int(iter_entry.get())
    roughness = float(rough_entry.get())
    displacement = float(disp_entry.get())
    width = int(width_entry.get())
    left_height = float(left_height_entry.get())
    right_height = float(right_height_entry.get())
    color = color_var.get()
    
    # Draw the first terrain (always present)
    x_vals, y_vals = generate_terrain(iterations, roughness, displacement, width, left_height, right_height)
    ax.plot(x_vals, y_vals, color=color)
    ax.set_ylim(bottom=0)  # Ensure y=0 is visible

    # Save the current terrain to cache
    last_terrain = (x_vals, y_vals, color)
    
    canvas.draw()

def choose_color():
    color = colorchooser.askcolor()[1]
    if color:
        color_var.set(color)

def add_terrain():
    global last_terrain

    if last_terrain is not None:
        terrain_data.append(last_terrain)
        last_terrain = None

    draw_terrain()

# Tkinter UI
root = tk.Tk()
root.title("Fractal Terrain Generator")

frame = tk.Frame(root)
frame.pack(side=tk.RIGHT, padx=10, pady=10)

tk.Label(frame, text="Iterations:").grid(row=0, column=0)
iter_entry = tk.Entry(frame)
iter_entry.grid(row=0, column=1)
iter_entry.insert(0, "8")

tk.Label(frame, text="Roughness:").grid(row=1, column=0)
rough_entry = tk.Entry(frame)
rough_entry.grid(row=1, column=1)
rough_entry.insert(0, "0.5")

tk.Label(frame, text="Displacement:").grid(row=2, column=0)
disp_entry = tk.Entry(frame)
disp_entry.grid(row=2, column=1)
disp_entry.insert(0, "50")

tk.Label(frame, text="Width:").grid(row=3, column=0)
width_entry = tk.Entry(frame)
width_entry.grid(row=3, column=1)
width_entry.insert(0, "1000")

tk.Label(frame, text="Left Height:").grid(row=4, column=0)
left_height_entry = tk.Entry(frame)
left_height_entry.grid(row=4, column=1)
left_height_entry.insert(0, "0")

tk.Label(frame, text="Right Height:").grid(row=5, column=0)
right_height_entry = tk.Entry(frame)
right_height_entry.grid(row=5, column=1)
right_height_entry.insert(0, "0")

color_var = tk.StringVar(value="brown")
tk.Button(frame, text="Choose Color", command=choose_color).grid(row=6, column=0, columnspan=2)

tk.Button(frame, text="Generate Terrain", command=draw_terrain).grid(row=7, column=0, columnspan=2)

tk.Button(frame, text="Add", command=add_terrain).grid(row=8, column=0, columnspan=2)

fig, ax = plt.subplots(figsize=(10, 5))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

root.mainloop()
