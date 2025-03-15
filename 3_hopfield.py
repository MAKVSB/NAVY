import numpy as np
import tkinter as tk

presets = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ],
    [
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0,
        0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0,
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0,
        0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0,
        0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0,
        0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0,
        0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0,
        0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ],
]


class HopfieldNetwork:
    def __init__(self, grid_size):
        self.grid_size = grid_size
        self.memory = np.zeros(grid_size * grid_size)

    def save(self, array: np.array):
        array_T = array.reshape(-1, 1) # Dvojtý transpose protože neumím s pythonem :D
        matrix = np.dot(array_T, array_T.T)
        unit_matrix = np.eye(self.grid_size * self.grid_size)
        new_image_memory = matrix - unit_matrix
        self.memory = self.memory + new_image_memory

    def repair(self, array: np.array, steps: int = 10):
        # Spočítat pro celý matrix
        for _ in range(steps):
            net_input = np.dot(self.memory, array)
            array = np.where(net_input >= 0, 1, -1)

        return array

    def repair_async(self, array: np.array, steps: int = 10):
        # Spočítat pro každý pixel zvlášť
        for _ in range(steps):
            for i in range(len(array)):
                net_input = np.dot(self.memory[i], array)
                array[i] = 1 if net_input > 0 else -1

        return array


class HopfieldNetworkUI:
    def __init__(self, master, h_network: HopfieldNetwork):
        self.square_size = 30  # Velikost pixelů v gridu
        self.preset = 0
        self.master = master
        self.master.title("Hopfield Network")
        self.grid_size = h_network.grid_size
        self.h_network = h_network
        self.grid = [
            [None for _ in range(self.grid_size)] for _ in range(self.grid_size)
        ]

        # Canvas pro bitmapu
        self.canvas = tk.Canvas(
            self.master,
            width=self.grid_size * self.square_size,
            height=self.grid_size * self.square_size,
            bg="white",
        )
        self.canvas.grid(row=0, column=0, padx=10, pady=10)

        # Klikatelná bitmapa
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                x1 = i * self.square_size
                y1 = j * self.square_size
                x2 = x1 + self.square_size
                y2 = y1 + self.square_size
                rect = self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill="white", outline="black", tags="rect"
                )
                self.grid[i][j] = rect  # Uloží referenci do gridu pro čtení a překreslování
                self.canvas.tag_bind(
                    rect, "<Button-1>", lambda e, i=i, j=j: self.toggle_cell(i, j)
                )

        # Tlačítka
        self.save_button = tk.Button(self.master, text="Save", command=self.save_grid)
        self.save_button.grid(row=1, column=0, pady=10)

        self.repair_button = tk.Button(self.master, text="Repair", command=self.repair)
        self.repair_button.grid(row=2, column=0, pady=10)

        self.repair_sync_button = tk.Button(
            self.master, text="Repair async", command=self.repair_async
        )
        self.repair_sync_button.grid(row=3, column=0, pady=10)

        self.clear_button = tk.Button(
            self.master, text="Clear", command=self.clear_grid
        )
        self.clear_button.grid(row=4, column=0, pady=10)

        self.preset1_button = tk.Button(
            self.master, text="Next preset", command=self.next_preset
        )
        self.preset1_button.grid(row=5, column=0, pady=10)

    def toggle_cell(self, i, j):
        current_color = self.canvas.itemcget(self.grid[i][j], "fill")
        new_color = "black" if current_color == "white" else "white"
        self.canvas.itemconfig(self.grid[i][j], fill=new_color)

    def get_grid_state(self):
        grid_state = [
            [
                self.canvas.itemcget(self.grid[i][j], "fill") == "black"
                for i in range(self.grid_size)
            ]
            for j in range(self.grid_size)
        ]

        # Převedení na 1 a -1
        return np.array([1 if value else -1 for value in np.ravel(grid_state)])

    def save_grid(self):
        self.h_network.save(self.get_grid_state())

    def repair_async(self):
        repaired_pattern = self.h_network.repair_async(self.get_grid_state())
        self.display_grid(repaired_pattern)

    def repair(self):
        repaired_pattern = self.h_network.repair(self.get_grid_state())
        self.display_grid(repaired_pattern)

    def clear_grid(self):
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                self.canvas.itemconfig(self.grid[i][j], fill="white")

    def display_grid(self, new_pattern):
        for j in range(self.grid_size):
            for i in range(self.grid_size):
                cell_value = new_pattern[j * self.grid_size + i]
                new_color = "black" if cell_value == 1 else "white"
                self.canvas.itemconfig(self.grid[i][j], fill=new_color)

    def next_preset(self):
        self.display_grid(presets[self.preset])
        self.preset = (self.preset + 1) % 3


if __name__ == "__main__":
    root = tk.Tk()
    grid_size = 11
    app = HopfieldNetworkUI(root, HopfieldNetwork(grid_size))
    root.mainloop()
