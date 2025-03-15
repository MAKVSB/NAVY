import tkinter as tk
from tkinter import Canvas, Entry, Label, Button
import math

slow = False

presets = [
    ("F+F+F+F", "F+F-F-FF+F+F-F", 90),
    ("F++F++F", "F+F--F+F", 60),
    ("F", "F[+F]F[-F]F", math.degrees(math.pi / 7)),
    ("F", "FF+[+F-F-F]-[-F+F+F]", math.degrees(math.pi / 8)),
]

def calc_end_point(start_x: int, start_y: int, degrees: int, length: int):
    radians = math.radians(degrees)
    end_x = start_x + length * math.cos(radians)
    end_y = start_y - length * math.sin(radians)
    return (end_x, end_y, degrees)

def draw_line(start_x: int, start_y: int, degrees: int, length: int, width: int):
    (end_x, end_y, degrees) = calc_end_point(start_x, start_y, degrees, length)
    canvas.create_line(
        start_x, start_y, end_x, end_y, fill="black", width=width, tags="zoomable"
    )
    if slow:
        canvas.update()
    return (end_x, end_y, degrees)


def draw_fractal(
    axiom,
    rule,
    start_x: int,
    start_y: int,
    degrees: int,
    length: int = 100,
    width: int = 3,
    deg_change = 90,
    nesting = 0,
):
    checkpoints = []
    ls_x = start_x
    ls_y = start_y
    ls_deg = degrees

    for char in axiom:
        if char == "F":
            # nesting skrze rekurzi
            if nesting != 0:
                (ls_x, ls_y, ls_deg) = draw_fractal(
                    rule,
                    rule,
                    ls_x,
                    ls_y,
                    ls_deg,
                    length,
                    width,
                    deg_change,
                    nesting - 1,
                )
            else:
                (ls_x, ls_y, ls_deg) = draw_line(
                    ls_x, ls_y, ls_deg, length, width
                )
        if char == "+":
            ls_deg -= deg_change
        if char == "-":
            ls_deg += deg_change
        if char == "b":
            (ls_x, ls_y, ls_deg) = calc_end_point(
                ls_x, ls_y, ls_deg, length, width
            )
        if char == "[":
            checkpoints.append((ls_x, ls_y, ls_deg))
        if char == "]":
            (ls_x, ls_y, ls_deg) = checkpoints.pop()

    canvas.update()
    return (ls_x, ls_y, ls_deg)


def btn_draw(preset=None):
    start_x = int(entries[fields[0][0]].get())
    start_y = int(entries[fields[1][0]].get())
    angle = int(entries[fields[2][0]].get())
    nesting = int(entries[fields[3][0]].get())
    length = int(entries[fields[4][0]].get())
    width = int(entries[fields[5][0]].get())

    if preset is not None:
        axiom = presets[preset][0]
        rule = presets[preset][1]
        deg_change = presets[preset][2]
    else:
        axiom = entries[fields2[0][0]].get()
        rule = entries[fields2[1][0]].get()
        deg_change = int(entries[fields2[2][0]].get())

    draw_fractal(
        axiom,
        rule,
        start_x,
        start_y,
        angle,
        length,
        width,
        deg_change,
        nesting,
    )


root = tk.Tk()
root.title("L-Systems Drawing")

# Create the canvas on the left
canvas = Canvas(root, width=600, height=600, bg="white")
canvas.grid(row=0, column=0, padx=10, pady=10)

# Create a frame for controls on the right
control_frame = tk.Frame(root)
control_frame.grid(row=0, column=1, padx=10, pady=10, sticky="n")

# Inputy
fields = [
    ["Starting x position (int)", 250],
    ["Starting y position (int)", 250],
    ["Starting angle (degrees)", 0],
    ["The number of nesting (int)", 3],
    ["Length of the line (int)", 10],
    ["Width of the line (int)", 3],
]
fields2 = [
    ["Axiom (F,+,-,[,])", "F+F+F+F"],
    ["Rule (F->F+..,L->L..)", "F+F-F-FF+F+F-F"],
    ["Angle (degree)", 90],
]
entries = {}

# Vykreslení inputů
for field in fields:
    Label(control_frame, text=field[0]).pack()
    entry = Entry(control_frame)
    entry.pack()
    entry.insert(0, field[1])
    entries[field[0]] = entry

# Vykreslení tlačítek
for id, text in enumerate(
    ["Draw first", "Draw second", "Draw third", "Draw fourth"],
):
    Button(
        control_frame, text=text, bg="lightgreen", command=lambda id=id: btn_draw(id)
    ).pack(pady=2)

# Vykreslení inputů #2
for field in fields2:
    Label(control_frame, text=field[0]).pack()
    entry = Entry(control_frame)
    entry.pack()
    entry.insert(0, field[1])
    entries[field[0]] = entry


# Custom draw and clear
Button(control_frame, text="Draw custom", bg="lightgreen", command=btn_draw).pack(
    pady=5
)
Button(
    control_frame,
    text="Clear canvas",
    bg="red",
    fg="white",
    command=lambda: canvas.delete("all"),
).pack(pady=5)

# Ovládání canvasu. (zoom, posun)
def start_pan(event):
    canvas.scan_mark(event.x, event.y)


def pan(event):
    canvas.scan_dragto(event.x, event.y, gain=1)


def zoom(factor):
    print(factor)
    x = canvas.canvasx(canvas.winfo_width() // 2)
    y = canvas.canvasy(canvas.winfo_height() // 2)
    canvas.scale("zoomable", x, y, factor, factor)
    canvas.configure(scrollregion=canvas.bbox("all"))


def on_key(event):
    if event.state == 20:  # Ctrl is held
        if event.keysym == "KP_Add":
            zoom(1.1)
        elif event.keysym == "KP_Subtract":
            zoom(0.9)


canvas.bind("<ButtonPress-1>", start_pan)
canvas.bind("<B1-Motion>", pan)
canvas.bind("<Button-4>", lambda e: zoom(1.1))
canvas.bind("<Button-5>", lambda e: zoom(0.9))
root.bind("<KeyPress>", on_key)

# Mainloop
root.mainloop()
