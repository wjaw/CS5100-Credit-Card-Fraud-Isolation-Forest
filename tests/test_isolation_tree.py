import numpy as np

from src.isolation_tree import IsolationTree


def test_isolation_tree():
    """
    Generate synthetic data and test the Isolation Tree implementation.
    """

    rng = np.random.default_rng(42)

    normal_data = rng.normal(
        loc=0,
        scale=1,
        size=(100, 3)
    )

    anomaly = np.array([[10, 10, 10]])
    X = np.vstack((normal_data, anomaly))

    tree = IsolationTree(random_state=42)
    tree.fit(X)

    normal_paths = np.array([
        tree.path_length(x)
        for x in normal_data
    ])

    anomaly_path = tree.path_length(
        anomaly[0]
    )

    average_normal_path = np.mean(
        normal_paths
    )

    print("Isolation Tree Test")
    print("-----------------------------")
    print(f"Total observations: {len(X)}")
    print(f"Maximum depth: {tree.max_depth_}")

    print(
        f"Average normal path length: "
        f"{average_normal_path:.4f}"
    )

    print(
        f"Anomaly path length: "
        f"{anomaly_path:.4f}"
    )

    assert np.all(np.isfinite(normal_paths))
    assert np.isfinite(anomaly_path)
    assert anomaly_path < average_normal_path

    print("Test passed successfully!")


if __name__ == "__main__":
    test_isolation_tree()