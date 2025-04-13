import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap

cmap = ListedColormap(['white', 'green', 'red', '#8B4513'])

# Parameters
size = 100
p = 0.05        # Probability of regrowth
f = 0.001       # Probability of spontaneous ignition
density = 0.5   # Initial forest density

# Cell states
EMPTY = 0
TREE = 1
BURNING = 2
BURNED = 3

# Initialize forest
def initialize_forest(size, density):
    forest = np.random.choice([BURNED, TREE], size=(size, size), p=[1-density, density])
    return forest

# Gets neighbors
def get_neighbors(i, j, size):
    return [
        ((i-1) % size, j),     # Up
        ((i+1) % size, j),     # Down
        (i, (j-1) % size),     # Left
        (i, (j+1) % size),     # Right
    ]

# Forest fire step
def update_forest(forest):
    new_forest = forest.copy()
    size = forest.shape[0]
    
    for i in range(size):
        for j in range(size):
            cell = forest[i, j]
            
            if cell == EMPTY or cell == BURNED:
                if np.random.random() < p:
                    new_forest[i, j] = TREE
            
            elif cell == TREE:
                # Get neighbor
                neighbors = get_neighbors(i, j, size)
                # Apply probabilities and fire behavior
                if any(forest[ni, nj] == BURNING for ni, nj in neighbors):
                    new_forest[i, j] = BURNING
                elif np.random.random() < f:
                    new_forest[i, j] = BURNING
            
            elif cell == BURNING:
                new_forest[i, j] = BURNED

    return new_forest

# Visualization
def animate(frame):
    global forest
    forest = update_forest(forest)
    mat.set_data(forest)
    return [mat]

# Initialize and animate
forest = initialize_forest(size, density)

fig, ax = plt.subplots()
mat = ax.matshow(forest, cmap=cmap, vmin=0, vmax=3)
plt.colorbar(mat, ticks=[0,1,2,3], label='State')
ani = animation.FuncAnimation(fig, animate, interval=100, blit=True, cache_frame_data=False)

plt.show()