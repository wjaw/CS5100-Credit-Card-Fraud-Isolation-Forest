import numpy as np

from src.isolation_tree import (
    IsolationTree,
    average_path_length
)


class IsolationForest:
    """
    Isolation Forest implementation.
    """

    def __init__(
        self,
        n_estimators=100,
        max_samples=256,
        random_state=None
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state

        self.trees = []
        self.sample_size_ = None
        self.n_features_ = None

    def fit(self, X):
        """
        Train the Isolation Forest.
        """
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.size == 0:
            raise ValueError(
                "X must be a non-empty 2D array."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "X must contain only finite values."
            )

        if self.n_estimators < 1:
            raise ValueError(
                "n_estimators must be positive."
            )

        if self.max_samples < 2 or len(X) < 2:
            raise ValueError(
                "At least two samples are required."
            )

        n_samples = X.shape[0]

        self.n_features_ = X.shape[1]

        self.sample_size_ = min(
            self.max_samples,
            n_samples
        )

        # Reset the forest and random generator
        self.trees = []

        rng = np.random.default_rng(
            self.random_state
        )

        # Construct each Isolation Tree
        for _ in range(self.n_estimators):

            indices = rng.choice(
                n_samples,
                size=self.sample_size_,
                replace=False
            )
            X_subset = X[indices]

            tree_seed = int(
                rng.integers(0, 2**32)
            )

            tree = IsolationTree(
                random_state=tree_seed
            )
            tree.fit(X_subset)
            self.trees.append(tree)
        return self

    def score_samples(self, X):
        """
        Calculate anomaly scores.
        """
        if not self.trees:
            raise ValueError(
                "The forest must be fitted first."
            )

        X = np.asarray(X, dtype=float)

        if (
            X.ndim != 2
            or X.shape[1] != self.n_features_
        ):
            raise ValueError(
                "X must match the training features."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "X must contain only finite values."
            )

        total_path_lengths = np.zeros(
            X.shape[0]
        )

        # Calculate path lengths across all trees
        for tree in self.trees:

            path_lengths = np.array([
                tree.path_length(x)
                for x in X
            ])

            total_path_lengths += path_lengths

  
        average_paths = (
            total_path_lengths / len(self.trees)
        )
        c = average_path_length(
            self.sample_size_
        )
        scores = 2 ** (-average_paths / c)

        return scores

    def predict(self, X, threshold):
        """
        Classify observations using a threshold.

        0 = Normal
        1 = Anomaly
        """
        if not 0 <= threshold <= 1:
            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        scores = self.score_samples(X)

        predictions = (
            scores >= threshold
        ).astype(int)

        return predictions
