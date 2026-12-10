import numpy as np


class Standardizer:

    def fit(self, X):

        X = np.asarray(X, dtype=float)

        self.mean_ = np.mean(X, axis=0)

        self.scale_ = np.std(X, axis=0)

        #Avoid division by zero
        self.scale_[self.scale_ == 0] = 1.0

        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        return (
            X - self.mean_
        ) / self.scale_

    def fit_transform(self, X):

        return self.fit(X).transform(X)


class TargetStandardizer:

    def fit(self, y):

        y = np.asarray(y, dtype=float).reshape(-1)

        self.mean_ = float(np.mean(y))

        self.scale_ = float(np.std(y))

        if self.scale_ == 0:
            self.scale_ = 1.0

        return self

    def transform(self, y):

        y = np.asarray(y, dtype=float).reshape(-1)

        return (
            y - self.mean_
        ) / self.scale_

    def inverse_transform(self, y):

        y = np.asarray(y, dtype=float).reshape(-1)

        return (
            y * self.scale_
        ) + self.mean_

    def fit_transform(self, y):

        return self.fit(y).transform(y)


def gaussian_elimination(A, b, tolerance=1e-12):

    """
    Solve Ax = b using Gaussian Elimination
    with Partial Pivoting.
    """

    A = np.array(A, dtype=float, copy=True)

    b = np.array(b, dtype=float, copy=True).reshape(-1)

    n = len(b)

    if A.shape != (n, n):
        raise ValueError("Matrix must be square.")

    #Forward elimination
    for k in range(n):

        #Find the largest pivot
        pivot_row = k + np.argmax(
            np.abs(A[k:, k])
        )

        if abs(A[pivot_row, k]) < tolerance:
            raise np.linalg.LinAlgError(
                "Singular or unstable system."
            )

        #Swap rows
        if pivot_row != k:

            A[[k, pivot_row]] = A[[pivot_row, k]]

            b[[k, pivot_row]] = b[[pivot_row, k]]

        #Eliminate entries below pivot
        for i in range(k + 1, n):

            factor = A[i, k] / A[k, k]

            A[i, k:] -= factor * A[k, k:]

            b[i] -= factor * b[k]

    #Back substitution
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):

        x[i] = (
            b[i] -
            np.dot(A[i, i + 1:], x[i + 1:])
        ) / A[i, i]

    return x