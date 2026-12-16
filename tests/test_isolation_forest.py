import numpy as np

from src.isolation_forest import IsolationForest


def test_isolation_forest():
    """
    Generate synthetic data and test the Isolation Forest implementation.
    """

    rng = np.random.default_rng(42)

    X_train = rng.normal(
        loc=0,
        scale=1,
        size=(1000, 3)
    )

    normal_test = rng.normal(
        loc=0,
        scale=1,
        size=(100, 3)
    )

    anomaly = np.array([[10, 10, 10]])

    X_test = np.vstack((
        normal_test,
        anomaly
    ))


    forest = IsolationForest(
        n_estimators=100,
        max_samples=256,
        random_state=42
    )
    forest.fit(X_train)

    # Calculate anomaly scores
    scores = forest.score_samples(X_test)

    normal_scores = scores[:-1]
    anomaly_score = scores[-1]

    print("Isolation Forest Test")
    print("-----------------------------")

    print(f"Number of trees: {len(forest.trees)}")

    print(
        f"Samples per tree: "
        f"{forest.sample_size_}"
    )

    print(
        f"Average normal anomaly score: "
        f"{np.mean(normal_scores):.4f}"
    )

    print(
        f"Artificial anomaly score: "
        f"{anomaly_score:.4f}"
    )

    # Verify forest construction
    assert len(forest.trees) == 100
    assert forest.sample_size_ == 256

    # Verify anomaly scores
    assert len(scores) == len(X_test)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0)
    assert np.all(scores <= 1)

    # Verify anomaly detection
    assert anomaly_score > np.mean(normal_scores)

    # Verify prediction functionality
    predictions = forest.predict(
        X_test,
        threshold=0.65
    )

    assert predictions[-1] == 1

    print(
        f"Artificial anomaly prediction: "
        f"{predictions[-1]}"
    )

    print("All tests passed successfully!")


if __name__ == "__main__":
    test_isolation_forest()
