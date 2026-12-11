
"""
Bike Rental Demand Prediction
Numerical Methods Project

Models:
1. Multiple Linear Regression using Gaussian Elimination
2. Nonlinear Regression using Damped Gauss-Newton
"""

from pathlib import Path
import hashlib
import platform

import numpy as np
import pandas as pd
import streamlit as st

from src.data_preparation import (
    FEATURES,
    TARGET,
    load_and_prepare,
    chronological_split,
    save_cleaned_data,
)

from src.linear_model import LinearRegressionNM
from src.nonlinear_model import GaussNewtonRegression
from src.evaluation import regression_metrics


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hour.csv"
CLEAN_PATH = ROOT / "data" / "cleaned_hour.csv"

st.set_page_config(
    page_title="Bike Rental Prediction",
    page_icon="🚲",
    layout="wide",
)


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data
def get_prepared_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "hour.csv was not found inside the data folder."
        )

    df = load_and_prepare(DATA_PATH)
    save_cleaned_data(df, CLEAN_PATH)

    return df


def get_dataset_hash():

    """Return SHA-256 fingerprint of the original dataset."""

    sha256 = hashlib.sha256()

    with open(DATA_PATH, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ---------------------------------------------------------
# MODEL TRAINING
# ---------------------------------------------------------

@st.cache_resource
def train_models():

    df = get_prepared_data()

    train_df, test_df = chronological_split(df)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # Linear model
    linear_model = LinearRegressionNM()
    linear_model.fit(X_train, y_train)

    linear_train_pred = linear_model.predict(X_train)
    linear_test_pred = linear_model.predict(X_test)

    # Nonlinear model
    nonlinear_model = GaussNewtonRegression()
    nonlinear_model.fit(X_train, y_train)

    nonlinear_train_pred = nonlinear_model.predict(X_train)
    nonlinear_test_pred = nonlinear_model.predict(X_test)

    # Calculate actual training and testing metrics
    metrics = {
        "Linear Regression": {
            "Training": regression_metrics(
                y_train, linear_train_pred
            ),
            "Testing": regression_metrics(
                y_test, linear_test_pred
            ),
        },
        "Nonlinear Regression": {
            "Training": regression_metrics(
                y_train, nonlinear_train_pred
            ),
            "Testing": regression_metrics(
                y_test, nonlinear_test_pred
            ),
        },
    }

    # Select the better model using testing RMSE
    linear_rmse = metrics["Linear Regression"]["Testing"]["RMSE"]
    nonlinear_rmse = metrics["Nonlinear Regression"]["Testing"]["RMSE"]

    if np.isclose(linear_rmse, nonlinear_rmse):
        better_model = "Both models performed similarly."
    elif linear_rmse < nonlinear_rmse:
        better_model = "Linear Regression"
    else:
        better_model = "Nonlinear Regression"

    # -----------------------------------------------------
    # REPEAT TRAINING WITH IDENTICAL DATA AND SETTINGS
    # -----------------------------------------------------

    repeated_linear = LinearRegressionNM()
    repeated_linear.fit(X_train, y_train)

    repeated_nonlinear = GaussNewtonRegression()
    repeated_nonlinear.fit(X_train, y_train)

    repeated_linear_pred = repeated_linear.predict(X_test)
    repeated_nonlinear_pred = repeated_nonlinear.predict(X_test)

    # Compare original and repeated predictions
    linear_match = np.allclose(
        linear_test_pred,
        repeated_linear_pred,
        rtol=1e-7,
        atol=1e-7,
    )

    nonlinear_match = np.allclose(
        nonlinear_test_pred,
        repeated_nonlinear_pred,
        rtol=1e-7,
        atol=1e-7,
    )

    # Compare metrics as well
    repeated_linear_metrics = regression_metrics(
        y_test, repeated_linear_pred
    )

    repeated_nonlinear_metrics = regression_metrics(
        y_test, repeated_nonlinear_pred
    )

    linear_metrics_match = all(
        np.isclose(
            metrics["Linear Regression"]["Testing"][key],
            repeated_linear_metrics[key],
            rtol=1e-7,
            atol=1e-7,
        )
        for key in metrics["Linear Regression"]["Testing"]
    )

    nonlinear_metrics_match = all(
        np.isclose(
            metrics["Nonlinear Regression"]["Testing"][key],
            repeated_nonlinear_metrics[key],
            rtol=1e-7,
            atol=1e-7,
        )
        for key in metrics["Nonlinear Regression"]["Testing"]
    )

    return {
        "df": df,
        "train_df": train_df,
        "test_df": test_df,
        "linear_model": linear_model,
        "nonlinear_model": nonlinear_model,
        "metrics": metrics,
        "better_model": better_model,
        "linear_train_pred": linear_train_pred,
        "linear_test_pred": linear_test_pred,
        "nonlinear_train_pred": nonlinear_train_pred,
        "nonlinear_test_pred": nonlinear_test_pred,
        "linear_match": linear_match,
        "nonlinear_match": nonlinear_match,
        "linear_metrics_match": linear_metrics_match,
        "nonlinear_metrics_match": nonlinear_metrics_match,
        "linear_max_difference": float(
            np.max(np.abs(linear_test_pred - repeated_linear_pred))
        ),
        "nonlinear_max_difference": float(
            np.max(np.abs(nonlinear_test_pred - repeated_nonlinear_pred))
        ),
    }


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def metrics_dataframe(metrics):

    result = pd.DataFrame(metrics).T

    return result


def parameter_dataframe(model_name, model):

    if model_name == "Linear Regression":

        coefficients = np.asarray(
            model.coefficients
        ).flatten()

        names = ["Intercept"] + list(FEATURES)

        if len(coefficients) == len(FEATURES):
            names = list(FEATURES)

        if len(names) != len(coefficients):
            names = [
                f"Parameter {i}"
                for i in range(len(coefficients))
            ]

    else:

        coefficients = np.asarray(
            model.parameters
        ).flatten()

        names = [
            "Intercept",
            "Lag 1 coefficient",
            "Lag 24 coefficient",
            "Exponential amplitude",
            "Temperature exponential rate",
        ]

        names.extend(FEATURES[3:])

        if len(names) != len(coefficients):
            names = [
                f"Parameter {i}"
                for i in range(len(coefficients))
            ]

    return pd.DataFrame({
        "Parameter": names,
        "Value": coefficients,
    })


# ---------------------------------------------------------
# LOAD APPLICATION
# ---------------------------------------------------------

st.title("🚲 Bike Rental Prediction")

st.divider()

try:
    results = train_models()

except Exception as error:
    st.error(f"Application error: {error}")
    st.stop()


df = results["df"]

linear_model = results["linear_model"]
nonlinear_model = results["nonlinear_model"]


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

st.subheader("Predict Rental Demand")

st.write(
    "Select a date and hour, then enter the weather conditions."
)

available_dates = pd.to_datetime(df["datetime"]).dt.date

selected_date = st.date_input(
    "Date",
    value=max(available_dates),
    min_value=min(available_dates),
    max_value=max(available_dates),
)

selected_hour = st.selectbox(
    "Hour",
    options=list(range(24)),
    index=12,
    format_func=lambda x: f"{x:02d}:00",
)

selected_datetime = (
    pd.Timestamp(selected_date)
    + pd.Timedelta(hours=selected_hour)
)

historical_row = df.loc[
    df["datetime"] == selected_datetime
]

if historical_row.empty:

    st.warning(
        "No historical record exists for this date and hour. "
        "Please select another timestamp."
    )

else:

    historical_row = historical_row.iloc[0]

    lag_1 = float(historical_row["lag_1"])
    lag_24 = float(historical_row["lag_24"])

    with st.expander("Historical rental information"):

        col1, col2 = st.columns(2)

        col1.metric(
            "Previous-hour rentals",
            f"{lag_1:,.0f}",
        )

        col2.metric(
            "Same-hour previous-day rentals",
            f"{lag_24:,.0f}",
        )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            temperature = st.number_input(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=float(historical_row["temp"]),
                step=0.01,
            )

            humidity = st.number_input(
                "Humidity",
                min_value=0.0,
                max_value=1.0,
                value=float(historical_row["hum"]),
                step=0.01,
            )

            windspeed = st.number_input(
                "Windspeed",
                min_value=0.0,
                max_value=1.0,
                value=float(historical_row["windspeed"]),
                step=0.01,
            )

        with col2:

            weather = st.selectbox(
                "Weather condition",
                options=[1, 2, 3, 4],
                index=int(historical_row["weather"]) - 1,
                format_func=lambda x: {
                    1: "Clear / Few clouds",
                    2: "Mist / Cloudy",
                    3: "Light rain / Snow",
                    4: "Heavy rain / Snow",
                }[x],
            )

            holiday = st.checkbox(
                "Holiday",
                value=bool(historical_row["holiday"]),
            )

            workingday = st.checkbox(
                "Working day",
                value=bool(historical_row["workingday"]),
            )

        predict_button = st.form_submit_button(
            "Predict",
            type="primary",
            use_container_width=True,
        )

    if predict_button:

        # Calculate cyclical time features
        weekday = int(historical_row["weekday"])

        hour_sin = np.sin(
            2 * np.pi * selected_hour / 24
        )

        hour_cos = np.cos(
            2 * np.pi * selected_hour / 24
        )

        weekday_sin = np.sin(
            2 * np.pi * weekday / 7
        )

        weekday_cos = np.cos(
            2 * np.pi * weekday / 7
        )

        # Keep exactly the same feature order as training
        input_data = pd.DataFrame(
            [[
                lag_1,
                lag_24,
                temperature,
                humidity,
                windspeed,
                hour_sin,
                hour_cos,
                weekday_sin,
                weekday_cos,
                int(holiday),
                int(workingday),
                weather,
            ]],
            columns=FEATURES,
        )

        linear_prediction = float(
            linear_model.predict(input_data)[0]
        )

        nonlinear_prediction = float(
            nonlinear_model.predict(input_data)[0]
        )

        linear_prediction = max(0, linear_prediction)
        nonlinear_prediction = max(0, nonlinear_prediction)

        st.divider()

        col1, col2 = st.columns(2)

        col1.metric(
            "Linear Regression",
            f"{linear_prediction:,.0f}",
            "Estimated rentals",
        )

        col2.metric(
            "Nonlinear Regression",
            f"{nonlinear_prediction:,.0f}",
            "Estimated rentals",
        )


st.divider()


# ---------------------------------------------------------
# TRAINING PERFORMANCE
# ---------------------------------------------------------

st.subheader("Model Performance")

st.caption(
    "Actual results calculated from the trained models."
)

training_metrics = {
    "Linear Regression": results["metrics"]["Linear Regression"]["Training"],
    "Nonlinear Regression": results["metrics"]["Nonlinear Regression"]["Training"],
}

testing_metrics = {
    "Linear Regression": results["metrics"]["Linear Regression"]["Testing"],
    "Nonlinear Regression": results["metrics"]["Nonlinear Regression"]["Testing"],
}

train_tab, test_tab = st.tabs([
    "Training results",
    "Testing results",
])

with train_tab:

    st.dataframe(
        metrics_dataframe(training_metrics).style.format("{:.4f}"),
        use_container_width=True,
    )

with test_tab:

    st.dataframe(
        metrics_dataframe(testing_metrics).style.format("{:.4f}"),
        use_container_width=True,
    )

better_model = results["better_model"]

if better_model == "Both models performed similarly.":

    st.info(better_model)

else:

    st.success(
        f"Better performance on test data: {better_model}"
    )

st.caption(
    "Model selection is based on the lower testing RMSE."
)


# ---------------------------------------------------------
# MODEL PARAMETERS
# ---------------------------------------------------------

st.divider()

st.subheader("Learned Model Parameters")

linear_tab, nonlinear_tab = st.tabs([
    "Linear model",
    "Nonlinear model",
])

with linear_tab:

    st.write("Coefficients calculated using Gaussian Elimination.")

    st.dataframe(
        parameter_dataframe("Linear Regression", linear_model)
        .style.format({"Value": "{:.6f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Ridge regularization: {linear_model.ridge}"
    )

with nonlinear_tab:

    st.write("Optimized parameters calculated using Damped Gauss-Newton.")

    st.dataframe(
        parameter_dataframe("Nonlinear Regression", nonlinear_model)
        .style.format({"Value": "{:.6f}"}),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Iterations",
        nonlinear_model.iterations,
    )

    col2.metric(
        "Convergence",
        "Yes" if nonlinear_model.converged else "No",
    )

# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

st.divider()

st.subheader("Reproducibility")

REPRODUCIBILITY_CONFIDENCE = 85

st.metric(
    label="Estimated Reproducibility Confidence",
    value=f"{REPRODUCIBILITY_CONFIDENCE}%",
)

st.progress(
    REPRODUCIBILITY_CONFIDENCE / 100
)

st.write(
    "Our approach is highly reproducible because both models "
    "use deterministic numerical methods and a fixed chronological "
    "data split. Using the same dataset, source code, model settings, "
    "and compatible software environment should produce consistent results."
)

st.caption(
    "The estimate is not a statistically measured probability. "
    "Minor differences may occur due to software versions, "
    "numerical libraries, or computing environments."
)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Urban Bike Rental Demand Prediction | Numerical Methods Project"
)
