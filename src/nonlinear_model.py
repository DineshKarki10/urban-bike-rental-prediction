"""
Nonlinear Regression Module

Method:
Nonlinear Least Squares

Numerical Method:
Damped Gauss-Newton

The Jacobian is approximated using
Central Finite Differences.
"""

import numpy as np

from .numerical_utils import (
    Standardizer,
    TargetStandardizer,
    gaussian_elimination
)


class GaussNewtonRegression:

    def __init__(
        self,
        max_iter=60,
        tolerance=1e-6,
        damping=1e-3
    ):

        self.max_iter = max_iter

        self.tolerance = tolerance

        self.initial_damping = damping

        self.history = []

        self.converged = False

        self.iterations = 0

    # ---------------------------------------
    # Nonlinear mathematical model
    # ---------------------------------------

    def _predict_scaled(self, X, theta):

        lag_1 = X[:, 0]

        lag_24 = X[:, 1]

        temp = X[:, 2]

        remaining_features = X[:, 3:]

        # Linear component: intercept, lags, temperature, remaining features
        linear_part = (
            theta[0]
            + theta[1] * lag_1
            + theta[2] * lag_24
            + theta[3] * temp
            + remaining_features @ theta[6:]
        )

        # Genuinely nonlinear exponential component on temperature.
        # rate * temp spans a clearly nonlinear range so exp() adds real
        # curvature beyond a plain linear term.
        exponential_part = (
            theta[4] *
            np.exp(
                np.clip(theta[5] * temp, -20, 20)
            )
        )

        return linear_part + exponential_part

    # ---------------------------------------
    # Jacobian using Central Differences
    # ---------------------------------------

    def _jacobian(self, X, theta):

        jacobian = np.empty(
            (len(X), len(theta))
        )

        for j in range(len(theta)):

            step = 1e-5 * (
                1.0 + abs(theta[j])
            )

            theta_plus = theta.copy()

            theta_minus = theta.copy()

            theta_plus[j] += step

            theta_minus[j] -= step

            f_plus = self._predict_scaled(
                X,
                theta_plus
            )

            f_minus = self._predict_scaled(
                X,
                theta_minus
            )

            # Central finite difference
            jacobian[:, j] = (
                f_plus - f_minus
            ) / (2.0 * step)

        return jacobian

    # ---------------------------------------
    # Training using Gauss-Newton
    # ---------------------------------------

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)

        y = np.asarray(y, dtype=float).reshape(-1)

        # Standardize input
        self.x_scaler = Standardizer()

        X_scaled = self.x_scaler.fit_transform(X)

        # Standardize target
        self.y_scaler = TargetStandardizer()

        y_scaled = self.y_scaler.fit_transform(y)

        # Initialize parameters
        # [intercept, lag1, lag24, temp_coeff,
        #  exponential amplitude, exponential rate,
        #  remaining coefficients]

        theta = np.zeros(
            6 + X_scaled.shape[1] - 3
        )

        theta[0] = np.mean(y_scaled)

        theta[1] = 0.35

        theta[2] = 0.35

        theta[3] = 0.0

        theta[4] = 0.10

        theta[5] = 1.0

        damping = self.initial_damping

        prediction = self._predict_scaled(
            X_scaled,
            theta
        )

        residual = y_scaled - prediction

        current_sse = float(
            np.sum(residual ** 2)
        )

        self.history = [{
            "iteration": 0,
            "sse": current_sse,
            "damping": damping
        }]

        # Iterative Gauss-Newton process
        for iteration in range(
            1,
            self.max_iter + 1
        ):

            residual = y_scaled - prediction

            # Calculate Jacobian
            J = self._jacobian(
                X_scaled,
                theta
            )

            # Construct normal equations
            A = J.T @ J

            b = J.T @ residual

            accepted_step = False

            # Try increasingly damped updates
            for _ in range(8):

                system = (
                    A +
                    damping * np.eye(A.shape[0])
                )

                try:

                    delta = gaussian_elimination(
                        system,
                        b
                    )

                except np.linalg.LinAlgError:

                    damping *= 10.0

                    continue

                candidate_theta = theta + delta

                candidate_prediction = (
                    self._predict_scaled(
                        X_scaled,
                        candidate_theta
                    )
                )

                candidate_residual = (
                    y_scaled - candidate_prediction
                )

                candidate_sse = float(
                    np.sum(candidate_residual ** 2)
                )

                # Accept only if error decreases
                if (
                    np.isfinite(candidate_sse)
                    and candidate_sse < current_sse
                ):

                    improvement = (
                        current_sse - candidate_sse
                    )

                    theta = candidate_theta

                    prediction = candidate_prediction

                    current_sse = candidate_sse

                    damping = max(
                        damping / 3.0,
                        1e-9
                    )

                    accepted_step = True

                    self.history.append({
                        "iteration": iteration,
                        "sse": current_sse,
                        "damping": damping
                    })

                    # Check convergence
                    if (
                        np.linalg.norm(delta)
                        < self.tolerance
                        or improvement < self.tolerance
                    ):

                        self.converged = True

                        self.iterations = iteration

                        self.parameters = theta

                        return self

                    break

                damping *= 10.0

            if not accepted_step:

                self.history.append({
                    "iteration": iteration,
                    "sse": current_sse,
                    "damping": damping
                })

                if damping > 1e12:
                    break

        self.parameters = theta

        self.iterations = iteration

        self.converged = (
            len(self.history) > 1
            and self.history[-1]["sse"]
            < self.history[0]["sse"]
        )

        return self

    # ---------------------------------------
    # Prediction
    # ---------------------------------------

    def predict(self, X):

        X_scaled = self.x_scaler.transform(X)

        prediction_scaled = (
            self._predict_scaled(
                X_scaled,
                self.parameters
            )
        )

        predictions = (
            self.y_scaler.inverse_transform(
                prediction_scaled
            )
        )

        return predictions