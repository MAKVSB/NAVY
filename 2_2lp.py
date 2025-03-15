import numpy as np


class Perceptron2LP:
    def __init__(
        self, input_size, hidden_size, output_size, learning_rate=0.01, epochs=1000
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.epochs = epochs

        # inicializace vah a biasů pro každou vrstvu
        self.W1 = np.random.randn(
            input_size, hidden_size
        )  # Váha pro input -> skrytá vrstva
        self.b1 = np.zeros((1, hidden_size))  # Bias pro skrytou vrstvu
        self.W2 = np.random.randn(
            hidden_size, output_size
        )  # Váha pro skrytá vrstva -> output
        self.b2 = np.zeros((1, output_size))  # Bias pro output

    def activation(self, x):
        return 1 / (1 + np.exp(-x))  # Sigmoid

    def activation_derivative(self, x):
        return x * (1 - x)  # Derivace sigmoidu

    def feedforward(self, X):
        # Z inputu do skryté vrstvy
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.activation(self.z1)

        # Ze skryté vrstvy do outputu
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.activation(self.z2)  # Output layer activation

        return self.a2

    def backpropagation(self, X, y):
        # Počítání chyby pro výstup
        output_error = y - self.a2
        output_delta = output_error * self.activation_derivative(self.a2)

        # Poočitání chyby pro skrytou vrstvu
        hidden_error = output_delta.dot(self.W2.T)
        hidden_delta = hidden_error * self.activation_derivative(self.a1)

        # Aktualizace vah
        self.W2 += self.a1.T.dot(output_delta) * self.learning_rate
        self.b2 += np.sum(output_delta, axis=0, keepdims=True) * self.learning_rate
        self.W1 += X.T.dot(hidden_delta) * self.learning_rate
        self.b1 += np.sum(hidden_delta, axis=0, keepdims=True) * self.learning_rate

    def train(self, X, y):
        for epoch in range(self.epochs):
            self.feedforward(X)
            self.backpropagation(X, y)

            if epoch % 100 == 0:
                loss = np.mean(np.square(y - self.a2))  # Kvadrát chyby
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
    mlp = Perceptron2LP(
        input_size=2, hidden_size=5, output_size=1, learning_rate=0.1, epochs=10000
    )
    mlp.train(X, y)

    # Výstup
    print("\nTest Results:")
    for x in X:
        prediction = mlp.predict(x.reshape(1, -1))
        print(
            f"Input: {x}, Predicted: {prediction[0][0]:.4f}, Expected: {y[np.where((X == x).all(axis=1))[0][0]][0]}"
        )
