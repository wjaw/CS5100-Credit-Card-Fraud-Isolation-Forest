import numpy as np


class Standardizer:
    """
    Z-score feature standardization
    implemented from scratch.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        """
        Calculate training feature statistics.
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

        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)

        # Prevent division by zero
        self.std_ = np.where(
            self.std_ == 0,
            1.0,
            self.std_
        )

        return self

    def transform(self, X):
        """
        Standardize using fitted statistics.
        """
        if self.mean_ is None:
            raise ValueError(
                "Standardizer must be fitted first."
            )

        X = np.asarray(X, dtype=float)

        if (
            X.ndim != 2
            or X.shape[1] != len(self.mean_)
        ):
            raise ValueError(
                "Input features do not match."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "X must contain only finite values."
            )

        return (
            X - self.mean_
        ) / self.std_

    def fit_transform(self, X):
        """
        Fit and transform training data.
        """
        return self.fit(X).transform(X)
