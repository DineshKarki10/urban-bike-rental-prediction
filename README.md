# Urban Bike Rental Demand Prediction

A Numerical Methods project that predicts hourly bike rental demand using two models built from scratch:

1. **Multiple Linear Regression** — Gaussian Elimination with partial pivoting
2. **Nonlinear Regression** — Damped Gauss-Newton with central finite-difference Jacobians

Both models are implemented with NumPy only (no scikit-learn regression solvers) and compared on a chronological train/test split. A Streamlit app provides interactive predictions, performance metrics, and learned parameters.

## Project Structure

```
urban-bike-rental-prediction/
├── main.py                  # Streamlit application (training + prediction UI)
├── Report.md                # Full project report
├── requirements.txt         # Python dependencies
├── data/
│   ├── hour.csv             # Original bike-sharing dataset
│   └── cleaned_hour.csv     # Cleaned/prepared dataset (generated at runtime)
└── src/
    ├── data_preparation.py  # Loading, cleaning, feature engineering, chronological split
    ├── evaluation.py        # Regression metrics (MAE, MSE, RMSE, R², MAPE)
    ├── linear_model.py      # Multiple Linear Regression (Gaussian Elimination)
    ├── nonlinear_model.py   # Nonlinear Regression (Damped Gauss-Newton)
    └── numerical_utils.py   # Standardizer, TargetStandardizer, Gaussian Elimination
```

## Features

- **From-scratch numerical methods**: no `sklearn.linear_model`; all solvers are custom NumPy implementations.
- **Deterministic, chronological split**: 80/20 train/test ordered by time (no shuffling).
- **Feature engineering**: cyclical encoding of hour/weekday, lag features (`lag_1`, `lag_24`), weather encoding.
- **Interactive Streamlit UI**: select an hour, view historical rentals, adjust weather inputs, and get Linear vs Nonlinear predictions side by side.
- **Model comparison**: test RMSE/MAE/R²/MAPE for both models; better model selected by lowest test RMSE.
- **Reproducibility**: deterministic training with reported match checks between repeated runs.

## Installation

```bash
# Clone or open the project folder
cd urban-bike-rental-prediction

# Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install streamlit  # used by main.py but not listed in requirements.txt
```

## Usage

Run the Streamlit app:

```bash
streamlit run main.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

### In the app

1. **Prediction**: pick an hour; the app loads the latest available historical record for that hour and shows previous-hour / previous-day rentals. Adjust temperature, humidity, windspeed, weather, holiday, and working day, then click **Predict** to see Linear and Nonlinear estimates side by side.
2. **Model Performance**: view Training and Testing results (MAE, MSE, RMSE, R², MAPE) for both models and the better model selected by test RMSE.
3. **Learned Model Parameters**: inspect coefficients (Linear) or optimized parameters (Nonlinear), plus iterations and convergence status.
4. **Reproducibility**: view the estimated reproducibility confidence (85%) based on deterministic methods and a fixed data split.

## Model Summary

| Model | Method | Test RMSE (approx.) | Test R² (approx.) |
|---|---|---|---|
| Linear Regression | Gaussian Elimination | ~96.74 | ~0.808 |
| Nonlinear Regression | Damped Gauss-Newton | ~96.73 | ~0.8078 |

The Nonlinear model achieves the lowest test RMSE by a narrow margin. See `Report.md` for the full report, including the bug fix that made the nonlinear model genuinely nonlinear (it previously degenerated into an identical linear fit).

## Key Files

- `main.py` — Streamlit app: data loading, training, prediction UI, metrics display.
- `src/data_preparation.py` — CSV loading, datetime construction, cyclical encoding, lag features, cleaning, chronological 80/20 split.
- `src/linear_model.py` — Multiple Linear Regression via normal equations + Gaussian Elimination with ridge regularization.
- `src/nonlinear_model.py` — Nonlinear least squares via Damped Gauss-Newton with central-difference Jacobian.
- `src/numerical_utils.py` — `Standardizer`, `TargetStandardizer`, `gaussian_elimination`.
- `src/evaluation.py` — MAE, MSE, RMSE, R², MAPE metrics and comparison helpers.

## Reproducibility

Estimated reproducibility confidence: **85%**. Both models use deterministic numerical methods and a fixed chronological split, so identical inputs produce consistent results across runs. Minor variation may come from library versions or floating-point behavior.

## References

1. Fanaee-T, H., & Gama, J. (2013). *Bike Sharing Dataset*. UCI Machine Learning Repository.
2. Press et al. (2007). *Numerical Recipes: The Art of Scientific Computing*.
3. Nocedal & Wright (2006). *Numerical Optimization*.
4. Streamlit. https://streamlit.io/
5. NumPy documentation. https://numpy.org/doc/
