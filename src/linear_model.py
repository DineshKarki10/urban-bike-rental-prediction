import os

import numpy as np
import pandas as pd

from src.data_preparation import load_data, prepare_data, split_data


def run_linear_model(X_train, X_test, y_train, y_test, feature_names, model_name):

    # Add intercept column
    X_train = np.column_stack((np.ones(len(X_train)), X_train))
    X_test = np.column_stack((np.ones(len(X_test)), X_test))

    # Solve coefficients using least squares
    coefficients = np.linalg.lstsq(X_train, y_train, rcond=None)[0]

    # Make predictions
    predictions = X_test @ coefficients

    # Calculate evaluation metrics
    errors = y_test - predictions

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    ss_res = np.sum(errors ** 2)
    ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - (ss_res / ss_total)

    # Display results
    print(f"\n========== {model_name} ==========")

    print("\nRegression Coefficients:")
    print(f"Intercept: {coefficients[0]:.6f}")

    for name, value in zip(feature_names, coefficients[1:]):
        print(f"{name}: {value:.6f}")

    print("\nEvaluation Metrics:")
    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    return predictions, coefficients, {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


def main():

    # Load and prepare data
    df = load_data()
    df, linear_features, _, target = prepare_data(df)

    print("Original dataset loaded and prepared.")
    print(f"Prepared observations: {len(df)}")

    # Validate selected features
    selected_data = df[linear_features + [target]]

    if selected_data.isnull().values.any():
        raise ValueError("Missing values found in selected features.")

    if not np.isfinite(selected_data.to_numpy()).all():
        raise ValueError("Invalid numerical values found.")

    print("\nAll selected features are numerical and valid.")

    # Chronological train-test split
    train_df, test_df = split_data(df, test_size=0.2)

    y_train = train_df[target].to_numpy(dtype=float)
    y_test = test_df[target].to_numpy(dtype=float)

    print("\n========== DATA SPLIT ==========")
    print(f"Training observations: {len(train_df)}")
    print(f"Testing observations: {len(test_df)}")

    # Final model: remove atemp due to multicollinearity
    features = [feature for feature in linear_features if feature != "atemp"]

    X_train = train_df[features].to_numpy(dtype=float)
    X_test = test_df[features].to_numpy(dtype=float)

    predictions, coefficients, metrics = run_linear_model(
        X_train,
        X_test,
        y_train,
        y_test,
        features,
        "Linear Model - Without atemp"
    )

    # Save results
    os.makedirs("results", exist_ok=True)

    pd.DataFrame([metrics]).to_csv(
        "results/linear_model_comparison.csv",
        index=False
    )

    pd.DataFrame({
        "timestamp": test_df["timestamp"].values,
        "Actual": y_test,
        "Predicted": predictions
    }).to_csv("results/linear_predictions_comparison.csv", index=False)

    pd.DataFrame({
        "Feature": ["Intercept"] + features,
        "Coefficient": coefficients
    }).to_csv("results/linear_coefficients.csv", index=False)

    print("\nResults saved in the results folder.")


if __name__ == "__main__":
    main()
