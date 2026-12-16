import numpy as np
from functools import lru_cache

@lru_cache(maxsize=None)
def average_path_length(n):
    """
    Calculate the expected additional path length for a leaf containing n observations.
    """
    if n <= 1:
        return 0.0

    if n == 2:
        return 1.0

    harmonic_number = np.sum(
        1.0 / np.arange(1, n)
    )

    return (
        2 * harmonic_number
        - 2 * (n - 1) / n
    )


class Node:
    """
    Node in isolation tree.
    """

    def __init__(
        self,
        size,
        feature_index=None,
        split_value=None,
        left=None,
        right=None,
        is_leaf=False
    ):
        self.size = size
        self.feature_index = feature_index
        self.split_value = split_value
        self.left = left
        self.right = right
        self.is_leaf = is_leaf


class IsolationTree:
    """
    Isolation Tree implementation
    """

    def __init__(
        self,
        max_depth=None,
        random_state=None
    ):
        self.max_depth = max_depth
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.root = None
        self.max_depth_ = None

    def fit(self, X):
        """
        Build isolation tree from training data.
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

        n_samples = X.shape[0]

        if self.max_depth is None:
            self.max_depth_ = int(
                np.ceil(np.log2(n_samples))
            )
        else:
            self.max_depth_ = self.max_depth

        self.root = self._build_tree(X, depth=0)

        return self

    def _build_tree(self, X, depth):
        """
        Recursively construct the isolation tree.
        """
        n_samples = X.shape[0]

        # Stopping conditions
        if (
            n_samples <= 1
            or depth >= self.max_depth_
        ):
            return Node(
                size=n_samples,
                is_leaf=True
            )

        # Find minimum and maximum feature values
        feature_min = np.min(X, axis=0)
        feature_max = np.max(X, axis=0)
        valid_features = np.where(
            feature_max > feature_min
        )[0]

        if len(valid_features) == 0:
            return Node(
                size=n_samples,
                is_leaf=True
            )

        
        feature_index = self.rng.choice(
            valid_features
        )
        split_value = self.rng.uniform(
            feature_min[feature_index],
            feature_max[feature_index]
        )

        
        left_mask = (
            X[:, feature_index] <= split_value
        )

        right_mask = ~left_mask

        # construct nodes
        left_child = self._build_tree(
            X[left_mask],
            depth + 1
        )

        right_child = self._build_tree(
            X[right_mask],
            depth + 1
        )

        return Node(
            size=n_samples,
            feature_index=feature_index,
            split_value=split_value,
            left=left_child,
            right=right_child
        )

    def path_length(self, x):
        """
        Calculate the path length of one observation.
        """
        if self.root is None:
            raise ValueError(
                "The tree must be fitted first."
            )

        return self._path_length(
            np.asarray(x),
            self.root,
            depth=0
        )

    def _path_length(self, x, node, depth):
        """
        Recursively traverse the isolation tree.
        """
        if node.is_leaf:
            return (
                depth
                + average_path_length(node.size)
            )

        if x[node.feature_index] <= node.split_value:
            return self._path_length(
                x,
                node.left,
                depth + 1
            )

        return self._path_length(
            x,
            node.right,
            depth + 1
        )
