"""Two regression algorithms. NumPy supplies the matrix and array operations."""

import numpy as np


class LinearRegression:
    """Least squares with a separate intercept."""

    def fit(self, x, y):
        # Centering lets us fit the slopes first, then recover the intercept.
        center = x.mean(axis=0)
        # The pseudoinverse works even when several features are redundant.
        self.weights = np.linalg.pinv(x - center) @ (y - y.mean())
        self.intercept = y.mean() - center @ self.weights
        return self

    def predict(self, x):
        return self.intercept + x @ self.weights


def grow_tree(x, y, depth, rng):
    """Leaves store a mean. Each branch stores a question and two answers."""
    if depth == 0 or len(y) < 8 or np.ptp(y) == 0:
        return y.mean()

    # Try a random subset of columns and three candidate cuts per column.
    count = int(np.sqrt(x.shape[1]))
    columns = rng.choice(x.shape[1], count, replace=False)
    best_error = ((y - y.mean()) ** 2).sum()
    best = None
    for column in columns:
        for cut in np.percentile(x[:, column], [25, 50, 75]):
            left = x[:, column] <= cut
            if left.sum() < 4 or (~left).sum() < 4:
                continue
            # Each child predicts its own average. Minimize total squared error.
            a, b = y[left], y[~left]
            error = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
            if error < best_error:
                best_error = error
                best = column, cut, left

    if best is None:
        return y.mean()
    column, cut, left = best
    lower = grow_tree(x[left], y[left], depth - 1, rng)
    upper = grow_tree(x[~left], y[~left], depth - 1, rng)
    return column, cut, lower, upper


def tree_prediction(tree, row):
    while isinstance(tree, tuple):
        column, cut, lower, upper = tree
        tree = lower if row[column] <= cut else upper
    return tree


class RandomForest:
    def __init__(self, depth=5, trees=32, seed=42):
        self.depth = depth
        self.trees = trees
        self.seed = seed

    def fit(self, x, y):
        rng = np.random.default_rng(self.seed)
        self.forest = []
        for _ in range(self.trees):
            # A bootstrap sample draws training rows with replacement.
            sample = rng.choice(len(y), len(y), replace=True)
            self.forest.append(grow_tree(x[sample], y[sample], self.depth, rng))
        return self

    def predict(self, x):
        votes = [[tree_prediction(tree, row) for row in x] for tree in self.forest]
        return np.mean(votes, axis=0)


class Pipeline:
    """Fit missing-value replacements once on each training window."""

    def __init__(self, model):
        self.model = model

    def fit(self, x, y):
        self.columns = list(x.columns)
        self.medians = x.median().fillna(0)
        self.model.fit(self.transform(x), y.to_numpy(dtype=float))
        return self

    def transform(self, x):
        if list(x.columns) != self.columns:
            raise ValueError("Feature names or order changed")
        return x.fillna(self.medians).to_numpy(dtype=float)

    def predict(self, x):
        return self.model.predict(self.transform(x))
