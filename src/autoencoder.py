import numpy as np


class Autoencoder:
    """
    Autoencoder for anomaly detection.
    """

    def __init__(
        self,
        input_dim=30,
        hidden_dim=16,
        latent_dim=8,
        learning_rate=0.001,
        random_state=42
    ):
        self.layer_sizes = [
            input_dim,
            hidden_dim,
            latent_dim,
            hidden_dim,
            input_dim
        ]

        self.learning_rate = learning_rate
        self.random_state = random_state

        self.weights = []
        self.biases = []
        self.loss_history = []

    def _initialize(self):
        """
        Initialize network weights and biases.
        """
        rng = np.random.default_rng(
            self.random_state
        )

        self.weights = []
        self.biases = []

        for i, (fan_in, fan_out) in enumerate(
            zip(
                self.layer_sizes[:-1],
                self.layer_sizes[1:]
            )
        ):
            scale = np.sqrt(
                (1 if i == 3 else 2) / fan_in
            )

            W = rng.normal(
                loc=0,
                scale=scale,
                size=(fan_in, fan_out)
            )

            b = np.zeros((1, fan_out))

            self.weights.append(W)
            self.biases.append(b)

    def _forward(self, X):
        """
        Forward propagation.
        """
        activations = [X]

        for i, (W, b) in enumerate(
            zip(self.weights, self.biases)
        ):
            z = activations[-1] @ W + b

            if i < len(self.weights) - 1:
                a = np.maximum(0, z)

            else:
                a = z

            activations.append(a)

        return activations

    def _backward(self, activations):
        """
        Calculate gradients using backpropagation.
        """
        X = activations[0]
        reconstructed = activations[-1]

        # Derivative of mean squared error
        delta = (
            2 * (reconstructed - X)
            / X.size
        )

        dW = [None] * len(self.weights)
        db = [None] * len(self.weights)

        # Traverse layers backward
        for i in reversed(
            range(len(self.weights))
        ):
            dW[i] = activations[i].T @ delta

            db[i] = np.sum(
                delta,
                axis=0,
                keepdims=True
            )

            if i > 0:
                delta = (
                    delta @ self.weights[i].T
                )
                delta = delta * (
                    activations[i] > 0
                )

        return dW, db

    def fit(
        self,
        X,
        epochs=20,
        batch_size=256,
        verbose=True
    ):
        """
        Train the Autoencoder using mini-batches
        """
        X = np.asarray(X, dtype=float)

        if (
            X.ndim != 2
            or X.shape[1] != self.layer_sizes[0]
            or len(X) == 0
            or not np.all(np.isfinite(X))
        ):
            raise ValueError(
                "Invalid training input."
            )

        if (
            epochs < 1
            or batch_size < 1
            or self.learning_rate <= 0
        ):
            raise ValueError(
                "Invalid training settings."
            )

        self._initialize()
        self.loss_history = []

        rng = np.random.default_rng(
            self.random_state
        )

        # Adam optimizer parameters
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8

        parameters = (
            self.weights + self.biases
        )

        # Initialize moment estimates
        m = [
            np.zeros_like(p)
            for p in parameters
        ]
        v = [
            np.zeros_like(p)
            for p in parameters
        ]
        t = 0

        for epoch in range(epochs):

            # Shuffle training observations only
            indices = rng.permutation(len(X))

            epoch_loss = 0.0

            for start in range(
                0,
                len(X),
                batch_size
            ):
                batch_indices = indices[
                    start:start + batch_size
                ]

                batch = X[batch_indices]

                # Forward propagation
                activations = self._forward(batch)

                reconstructed = activations[-1]

                epoch_loss += np.sum(
                    (reconstructed - batch) ** 2
                )

                # Backpropagation
                dW, db = self._backward(
                    activations
                )

                gradients = dW + db

                # Adam optimization
                t += 1

                for i, (p, g) in enumerate(
                    zip(parameters, gradients)
                ):
                    m[i] = (
                        beta1 * m[i]
                        + (1 - beta1) * g
                    )

                    v[i] = (
                        beta2 * v[i]
                        + (1 - beta2) * g ** 2
                    )

                    m_hat = m[i] / (
                        1 - beta1 ** t
                    )

                    v_hat = v[i] / (
                        1 - beta2 ** t
                    )

                    p -= (
                        self.learning_rate
                        * m_hat
                        / (np.sqrt(v_hat) + epsilon)
                    )

            # Average reconstruction loss
            loss = epoch_loss / X.size

            self.loss_history.append(
                float(loss)
            )

            if verbose:
                print(
                    f"Epoch {epoch + 1}/{epochs}"
                    f" - Loss: {loss:.6f}"
                )

        return self

    def reconstruct(self, X):
        """
        Reconstruct input observations.
        """
        if not self.weights:
            raise ValueError(
                "Fit the model first."
            )

        X = np.asarray(X, dtype=float)

        if (
            X.ndim != 2
            or X.shape[1] != self.layer_sizes[0]
            or not np.all(np.isfinite(X))
        ):
            raise ValueError(
                "Invalid input."
            )

        return self._forward(X)[-1]

    def score_samples(self, X):
        """
        Return reconstruction error for each observation.
        """
        X = np.asarray(X, dtype=float)

        reconstructed = self.reconstruct(X)

        scores = np.mean(
            (X - reconstructed) ** 2,
            axis=1
        )

        return scores

    def predict(self, X, threshold):
        """
        Classify observations using a reconstruction error threshold.
        """
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError(
                "Threshold must be finite "
                "and non-negative."
            )

        scores = self.score_samples(X)

        return (
            scores >= threshold
        ).astype(int)
