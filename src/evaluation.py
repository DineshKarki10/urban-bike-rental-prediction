
"""
Model Evaluation Module

Calculates:
1. MAE
2. MSE
3. RMSE
4. R-squared
5. MAPE

Also compares both models.
"""

import numpy as np
import pandas as pd


def regression_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    # Mean Absolute Error
    mae = np.mean(
        np.abs(errors)
    )

    # Mean Squared Error
    mse = np.mean(
        errors ** 2
    )

    # Root Mean Squared Error
    rmse = np.sqrt(mse)

    # R-squared
    ss_res = np.sum(
        errors ** 2
    )

    ss_total = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    r2 = (
        1 - ss_res / ss_total
        if ss_total != 0
        else np.nan
    )

    # Mean Absolute Percentage Error
    nonzero = np.abs(actual) > 1e-9

    if np.any(nonzero):

        mape = np.mean(
            np.abs(
                errors[nonzero] / actual[nonzero]
            )
        ) * 100

    else:

        mape = np.nan

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R²": float(r2),
        "MAPE (%)": float(mape)
    }


def comparison_table(y_true, predictions):

    results = []

    for model_name, y_pred in predictions.items():

        metrics = regression_metrics(
            y_true,
            y_pred
        )

        results.append({
            "Model": model_name,
            **metrics
        })

    return pd.DataFrame(
        results
    ).set_index("Model")


def determine_better_model(metrics):

    # Lowest RMSE is our primary selection criterion.
    ordered = metrics.sort_values(
        ["RMSE", "MAE"]
    )

    if len(ordered) < 2:

        return str(ordered.index[0])

    first = ordered.iloc[0]

    second = ordered.iloc[1]

    if np.isclose(
        first["RMSE"],
        second["RMSE"],
        rtol=1e-5,
        atol=1e-5
    ):

        return (
            "Tie: test RMSE values are very similar. "
            f"{ordered.index[0]} has slightly lower MAE."
        )

    return str(ordered.index[0])
