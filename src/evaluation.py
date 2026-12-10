"""
Linear Regression Module

Method:
Multiple Linear Regression

Numerical Method:
Gaussian Elimination with Partial Pivoting
"""

import numpy as np

from .numerical_utils import (
    Standardizer,
    TargetStandardizer,
    gaussian_elimination
)


class LinearRegressionNM:

    def __init__(self, ridge=1e-6):

        self.ridge = ridge

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)

        y = np.asarray(y, dtype=float).reshape(-1)

        # Standardize input features
        self.x_scaler = Standardizer()

        X_scaled = self.x_scaler.fit_transform(X)

        # Standardize target
        self.y_scaler = TargetStandardizer()

        y_scaled = self.y_scaler.fit_transform(y)

        # Add intercept column
        design_matrix = np.column_stack([
            np.ones(len(X_scaled)),
            X_scaled
        ])

        # Construct normal equations
        A = design_matrix.T @ design_matrix

        b = design_matrix.T @ y_scaled

        # Small ridge penalty for numerical stability
        penalty = np.eye(A.shape[0]) * self.ridge

        # Do not penalize intercept
        penalty[0, 0] = 0.0

        A = A + penalty

        # Solve using our own Gaussian Elimination
        self.coefficients = gaussian_elimination(
            A,
            b
        )

        return self

    def predict(self, X):

        X_scaled = self.x_scaler.transform(X)

        design_matrix = np.column_stack([
            np.ones(len(X_scaled)),
            X_scaled
        ])

        predictions_scaled = (
            design_matrix @ self.coefficients
        )

        # Convert predictions to original scale
        predictions = self.y_scaler.inverse_transform(
            predictions_scaled
        )

        return predictions