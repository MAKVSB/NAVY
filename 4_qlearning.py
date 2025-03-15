import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import matplotlib as mpl

cmap = mpl.colormaps["Set3"].resampled(4)
# Konstanty a layout mapy
FREE = 0
MOUSE = 1
CHEESE = 2
WALL = 3
maze = np.array(
    [
        [0, 0, 0, 3, 2],
        [3, 3, 0, 3, 0],
        [1, 0, 0, 0, 0],
        [0, 3, 3, 3, 0],
        [0, 0, 0, 0, 0],
    ]
)

# Q-learning parametery
alpha = 0.1  # Learning rate
gamma = 0.9  # Discount factor
epsilon = 0.1  # Exploration rate
episodes = 500

# Akce: Nahoru, Dolů, Doleva, Doprava
actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

# Počáteční pozice a stav tabulky
start_pos = tuple(map(int, np.argwhere(maze == MOUSE)[0]))
goal_pos = tuple(map(int, np.argwhere(maze == CHEESE)[0]))
q_table = np.zeros((*maze.shape, len(actions)))


def is_valid(pos):
    x, y = pos
    return 0 <= x < maze.shape[0] and 0 <= y < maze.shape[1] and maze[x, y] != WALL


def choose_action(state):
    if np.random.rand() < epsilon:
        return np.random.choice(len(actions))
    return np.argmax(q_table[state])


def step(state, action_idx):
    move = actions[action_idx]
    next_state = (state[0] + move[0], state[1] + move[1])
    if not is_valid(next_state):
        return state, -7  # Panelizace za pokus o trefení zdi
    if next_state == goal_pos:
        return next_state, 100  # Odměna za sýr
    return next_state, -1  # Malá penalizace jako motivace najít kratší cestu


# Trénování
for episode in range(episodes):
    state = start_pos
    while state != goal_pos:
        # Náhodná akce a přesun do dalšího stavu 
        action = choose_action(state)
        next_state, reward = step(state, action)
        best_next = np.max(q_table[next_state])
        # Uložení do tabulky
        q_table[state + (action,)] += alpha * (
            reward + gamma * best_next - q_table[state + (action,)]
        )
        state = next_state


# Rekonstrukce cesty
def get_optimal_path():
    path = [start_pos]
    state = start_pos
    visited = set()
    while state != goal_pos:
        # Volba nejlepší možné akce
        action = np.argmax(q_table[state])
        # Přesun do dalšího stavu
        next_state, _ = step(state, action)
        if next_state in visited:
            break
        path.append(next_state)
        visited.add(state)
        state = next_state
    return path


path = get_optimal_path()

# Animace
fig, ax = plt.subplots()
im = ax.imshow(maze, cmap=cmap, vmin=0, vmax=3)
(mouse_dot,) = ax.plot([], [], "ko", markersize=10)


def init():
    mouse_dot.set_data([], [])
    return im, mouse_dot


def animate(i):
    pos = path[i]
    mouse_dot.set_data([pos[1]], [pos[0]])
    return im, mouse_dot


ani = animation.FuncAnimation(
    fig,
    animate,
    frames=len(path),
    init_func=init,
    interval=500,
    blit=True,
    repeat=False,
)

plt.title("Mouse Finding Cheese")
plt.show()
