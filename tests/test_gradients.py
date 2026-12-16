import numpy as np

from src.autoencoder import Autoencoder


def test_gradients():
    """
    Calculate and test gradients of autoencoder
    """

    rng = np.random.default_rng(42)

    X = rng.normal(size=(5, 4))

    model = Autoencoder(
        input_dim=4,
        hidden_dim=3,
        latent_dim=2,
        random_state=42
    )

    model._initialize()

    
    for bias in model.biases[:-1]:
        bias[:] = 0.1

    activations = model._forward(X)

    dW, db = model._backward(activations)

    parameters = model.weights + model.biases

    gradients = dW + db

    epsilon = 1e-5

    analytical_values = []
    numerical_values = []

    def loss():
        reconstructed = model._forward(X)[-1]

        return np.mean(
            (reconstructed - X) ** 2
        )

    # Check every weight and bias
    for parameter, gradient in zip(
        parameters,
        gradients
    ):

        for index in np.ndindex(
            parameter.shape
        ):

            original = parameter[index]

            parameter[index] = (
                original + epsilon
            )

            loss_plus = loss()

            parameter[index] = (
                original - epsilon
            )

            loss_minus = loss()

            parameter[index] = original

            numerical_gradient = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

            analytical_values.append(
                gradient[index]
            )

            numerical_values.append(
                numerical_gradient
            )

    analytical_values = np.array(
        analytical_values
    )

    numerical_values = np.array(
        numerical_values
    )

    difference = np.linalg.norm(
        analytical_values - numerical_values
    )

    denominator = (
        np.linalg.norm(analytical_values)
        + np.linalg.norm(numerical_values)
    )

    relative_error = difference / max(
        denominator,
        1e-12
    )

    print("Autoencoder Gradient Check")
    print("=" * 40)

    print(
        f"Parameters checked: "
        f"{len(analytical_values)}"
    )

    print(
        f"Relative gradient error: "
        f"{relative_error:.10e}"
    )

    assert relative_error < 1e-6

    print("Gradient check passed!")


if __name__ == "__main__":
    test_gradients()
