import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

# Initial parameters
width, height = 800, 800
max_iter = 100
zoom = 1.0
center_x, center_y = -0.5, 0.0
_set = "Mandelbrot"

fig, ax = plt.subplots(figsize=(8, 8))

# Matematická definice setů
def mandelbrot_set(center_x, center_y, zoom):
    x_range = 3.0 / zoom
    y_range = 2.0 / zoom

    x = np.linspace(center_x - x_range / 2, center_x + x_range / 2, width, dtype=np.float32)
    y = np.linspace(center_y - y_range / 2, center_y + y_range / 2, height, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    Z = np.zeros(C.shape, dtype=np.complex64)
    div_time = np.full(C.shape, max_iter, dtype=np.int32)

    mask = np.full(C.shape, True, dtype=bool)

    for i in range(max_iter):
        Z[mask] = Z[mask] ** 2 + C[mask]
        escaped = np.abs(Z) > 2
        div_time[mask & escaped] = i
        mask &= ~escaped
        if not mask.any():
            break

    return div_time, x.min(), x.max(), y.min(), y.max()

def julia_set(center_x, center_y, zoom, c_real, c_imag, width=800, height=600, max_iter=256):
    x_range = 3.0 / zoom
    y_range = 2.0 / zoom
    
    x = np.linspace(center_x - x_range / 2, center_x + x_range / 2, width, dtype=np.float32)
    y = np.linspace(center_y - y_range / 2, center_y + y_range / 2, height, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    
    Z = X + 1j * Y
    C = complex(c_real, c_imag)
    div_time = np.full(Z.shape, max_iter, dtype=np.int32)
    mask = np.full(Z.shape, True, dtype=bool)
    
    for i in range(max_iter):
        Z[mask] = Z[mask] ** 2 + C
        escaped = np.abs(Z) > 2
        div_time[mask & escaped] = i
        mask &= ~escaped
        if not mask.any():
            break
    
    return div_time, x.min(), x.max(), y.min(), y.max()

def update_plot():
    global _set

    if _set == "Mandelbrot":
        div_time, xmin, xmax, ymin, ymax = mandelbrot_set(center_x-0.15, center_y, zoom)
    else:
        div_time, xmin, xmax, ymin, ymax = julia_set(center_x+0.5, center_y, zoom, -0.7, 0.27015)
    ax.clear()
    ax.imshow(div_time, extent=[xmin, xmax, ymin, ymax], cmap=plt.cm.hsv, norm=colors.Normalize(vmin=0, vmax=max_iter))
    ax.set_title(f"{_set} Set (Zoom: {zoom:.2f})")
    fig.canvas.draw()

def on_key(event):
    global zoom
    global center_x
    global center_y
    global _set

    zoom_step = 0.1
    move_step = 0.1

    if event.key == '+':
        zoom += zoom_step
    elif event.key == '-':
        zoom -= zoom_step
    elif event.key == 'up':
        center_y -= move_step
    elif event.key == 'down':
        center_y += move_step
    elif event.key == 'left':
        center_x -= move_step
    elif event.key == 'right':
        center_x += move_step
    elif event.key == 'c':
        if _set == "Mandelbrot":
            _set = "Julia"
        else:
            _set = "Mandelbrot"
    update_plot()

# Connect key press event
fig.canvas.mpl_connect('key_press_event', on_key)

# Initial plot
update_plot()
plt.show()
