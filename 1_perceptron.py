import numpy as np
import matplotlib.pyplot as plt


class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None

    def activation(self, x):
        return 1 if x >= 0 else 0

    def train(self, X, y):
        # prázdné pole vah
        self.weights = np.zeros(X.shape[1] + 1)

        # v každé epoše, pro každý bod uprav váhy
        for _ in range(self.epochs):
            changed = False
            for xi, target in zip(X, y):
                xi = np.insert(xi, 0, 1)  # přidáme bias
                prediction = self.activation(np.dot(self.weights, xi))
                error = target - prediction
                if error != 0:
                    changed = True
                self.weights += self.learning_rate * error * xi
            if not changed:
                return

    def predict(self, x):
        x = np.insert(x, 0, 1)  # přidáme bias vstup
        return self.activation(np.dot(self.weights, x))

    def draw_line(self):
        w = self.weights
        x_vals = np.linspace(-10, 10, 100)
        y_vals = -(w[1] * x_vals + w[0]) / w[2]  # z rovnice: w0 + w1*x + w2*y = 0
        plt.plot(x_vals, y_vals, "k--", label="rozhodovací hranice")


# Generování dat pro trénování perceptronu
def generate_data(f, n_samples=100):
    X = np.random.uniform(-10, 10, (n_samples, 2))  # náhodné body (x, y)
    y = np.array(
        [1 if point[1] > f(point[0]) else 0 for point in X]
    )  # 1 pokud je nad funkcí
    return X, y


if __name__ == "__main__":

    def f(x):
        return 3 * x + 2

    # Vygeneruj trénovací data
    X, y = generate_data(f, n_samples=200)

    # Vytrénuj perceptron
    perceptron = Perceptron(learning_rate=0.01, epochs=10)
    perceptron.train(X, y)

    plt.figure(figsize=(8, 6))
    for point, label in zip(X, y):
        color = "blue" if label == 1 else "red"
        title = "body nad" if label == 1 else "body pod"
        plt.scatter(point[0], point[1], color=color, s=10)

    # Vykreslím natrénovanou rozhodovací hranici
    perceptron.draw_line()

    # vykresli původní funkci
    xs = np.linspace(-10, 10, 10)
    ys = f(xs)
    plt.plot(xs, ys, color="green", label="Původní hranice")

    plt.xlim(-10, 10)
    plt.ylim(-10, 10)

    plt.legend()
    plt.title("Perceptron - klasifikace bodů nad/pod f(x)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.show()
