import numpy as np

from src.autoencoder import Autoencoder
from src.standardization import Standardizer


def test_autoencoder():
    """
    Test the Autoencoder implementation with synthetic data.
    """

    rng = np.random.default_rng(42)

    
    projection = rng.normal(size=(2, 6))
    
    X_train = (
        rng.normal(size=(1000, 2))
        @ projection
    )

    normal_test = (
        rng.normal(size=(100, 2))
        @ projection
    )
    anomaly = np.array([
        [10.0, -10.0, 10.0,
         -10.0, 10.0, -10.0]
    ])

    X_test = np.vstack((
        normal_test,
        anomaly
    ))
    standardizer = Standardizer()

    X_train_scaled = (
        standardizer.fit_transform(X_train)
    )

    X_test_scaled = (
        standardizer.transform(X_test)
    )

    assert np.allclose(
        np.mean(X_train_scaled, axis=0),
        0,
        atol=1e-8
    )
    assert np.allclose(
        np.std(X_train_scaled, axis=0),
        1,
        atol=1e-8
    )

    # Build a smaller Autoencoder
    model = Autoencoder(
        input_dim=6,
        hidden_dim=16,
        latent_dim=2,
        learning_rate=0.001,
        random_state=42
    )

    print("Autoencoder Test")
    print("=" * 40)

    # Train the Autoencoder
    model.fit(
        X_train_scaled,
        epochs=50,
        batch_size=64,
        verbose=True
    )

    # Calculate reconstruction error
    scores = model.score_samples(
        X_test_scaled
    )

    normal_scores = scores[:-1]
    anomaly_score = scores[-1]

    reconstructed = model.reconstruct(
        X_test_scaled
    )

    print("\nAutoencoder Test Results")
    print("-" * 40)

    print(
        f"Initial training loss: "
        f"{model.loss_history[0]:.6f}"
    )

    print(
        f"Final training loss: "
        f"{model.loss_history[-1]:.6f}"
    )

    print(
        f"Average normal reconstruction error: "
        f"{np.mean(normal_scores):.6f}"
    )

    print(
        f"Artificial anomaly reconstruction error: "
        f"{anomaly_score:.6f}"
    )

    print(
        f"Reconstructed shape: "
        f"{reconstructed.shape}"
    )

    # Verify that training reduced the loss
    assert (
        model.loss_history[-1]
        < model.loss_history[0]
    )
    assert (
        reconstructed.shape
        == X_test_scaled.shape
    )

    # Verify valid anomaly scores
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0)

    # Verify anomaly detection
    assert anomaly_score > np.mean(normal_scores)

    print("\nAll tests passed successfully!")


if __name__ == "__main__":
    test_autoencoder()
