import numpy as np


class PerceptronMLP:
    def __init__(
        self, input_size, hidden_sizes, output_size, learning_rate=0.01, epochs=1000
    ):
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes  # List of sizes for each hidden layer
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.epochs = epochs

        # inicializace vah a biasů pro každou vrstvu
        self.weights = []
        self.biases = []

        # Váha pro input -> 1. skrytá vrstva
        self.weights.append(np.random.randn(input_size, hidden_sizes[0]))
        self.biases.append(np.zeros((1, hidden_sizes[0])))

        # Chainování skrytých vrstev
        for i in range(1, len(hidden_sizes)):
            self.weights.append(np.random.randn(hidden_sizes[i - 1], hidden_sizes[i]))
            self.biases.append(np.zeros((1, hidden_sizes[i])))

        # Váha pro skrytá vrstva -> output
        self.weights.append(np.random.randn(hidden_sizes[-1], output_size))
        self.biases.append(np.zeros((1, output_size)))

    def activation(self, x):
        return 1 / (1 + np.exp(-x))  # Sigmoid

    def activation_derivative(self, x):
        return x * (1 - x)  # Derivace sigmoidu

    def feedforward(self, X):
        self.a = [X]  # Výsledky pro vrstvy

        # Projít jednostlivě všechny vrstvy
        for i in range(len(self.weights)):
            z = np.dot(self.a[-1], self.weights[i]) + self.biases[i]
            a = self.activation(z)
            self.a.append(a)

        return self.a[-1]

    def backpropagation(self, X, y):
        # Počítání chyby pro výstup
        output_error = y - self.a[-1]
        output_delta = output_error * self.activation_derivative(self.a[-1])

        # Zpětný průchod přes skryté vrstvy
        deltas = [output_delta]
        for i in range(len(self.weights) - 2, -1, -1):
            error = deltas[-1].dot(self.weights[i + 1].T)
            delta = error * self.activation_derivative(self.a[i + 1])
            deltas.append(delta)

        # Opět popředná aktualizace vah
        deltas.reverse()
        for i in range(len(self.weights)):
            self.weights[i] += self.a[i].T.dot(deltas[i]) * self.learning_rate
            self.biases[i] += (
                np.sum(deltas[i], axis=0, keepdims=True) * self.learning_rate
            )

    def train(self, X, y):
        for epoch in range(self.epochs):
            self.feedforward(X)
            self.backpropagation(X, y)

            if epoch % 100 == 0:
                loss = np.mean(np.square(y - self.a[-1]))  # Kvadrát chyby
                print(f"Epoch {epoch}/{self.epochs}, Loss: {loss}")

    def predict(self, X):
        return self.feedforward(X)


if __name__ == "__main__":
    # XOR problém ze zadání
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array(
        [
            [0],
            [1],
            [1],
            [0],
        ]
    )

    # Inicializace a trénování
    mlp = PerceptronMLP(
        input_size=2,
        hidden_sizes=[4, 2],
        output_size=1,
        learning_rate=0.1,
        epochs=10000,
    )
    mlp.train(X, y)

    # Výstup
    print("\nTest Results:")
    for x in X:
        prediction = mlp.predict(x.reshape(1, -1))
        print(
            f"Input: {x}, Predicted: {prediction[0][0]:.4f}, Expected: {y[np.where((X == x).all(axis=1))[0][0]][0]}"
        )
