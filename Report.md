# Urban Bike Rental Demand Prediction — Project Report

## Introduction

### Dataset
The project uses the **Bike Sharing Dataset** (`data/hour.csv`), which records hourly bike rental demand from a bike-sharing system. The file contains **17,379 hourly observations** spanning two years (2011–2012). Each row includes:

- Temporal fields: `instant`, `dteday`, `season`, `yr`, `mnth`, `hr`, `weekday`, `holiday`, `workingday`
- Weather fields: `weathersit`, `temp`, `atemp`, `hum`, `windspeed`
- Demand fields: `casual`, `registered`, and the target `cnt` (total rentals = casual + registered)

### Problem Statement
The objective is to **predict hourly bike rental demand (`cnt`)** given temporal and weather conditions. Accurate demand forecasts enable bike-sharing operators to rebalance bike availability across stations, reduce user wait times, and optimize fleet management.

### Objectives
1. Build a **multiple linear regression** model from scratch using Gaussian Elimination with partial pivoting.
2. Build a **nonlinear regression** model from scratch using Damped Gauss-Newton with central finite-difference Jacobians.
3. Compare both models on identical train/test splits and select the better performer by test RMSE.
4. Deliver a Streamlit application that predicts demand for a selected hour and reports training/testing performance and learned parameters.

---

## EDA

### Target distribution (`cnt`)
The rental count `cnt` is right-skewed: most hours have low-to-moderate demand, with peak demand during commuting hours (morning and evening) and on warm, clear weekdays. Demand ranges from near-zero (cold, rainy, holiday nights) to several hundred rentals per hour.

### Feature engineering
To make the raw CSV suitable for both models, `src/data_preparation.py` performs:

- **Datetime construction**: combines `dteday` and `hr` into a single `datetime` column, then sorts chronologically and drops duplicate timestamps.
- **Cyclical encoding**: `hour` and `weekday` are encoded as sine/cosine pairs (`hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`) so that wrap-around (23:00 → 00:00; Sunday → Monday) is continuous.
- **Lag features**: `lag_1` (previous-hour rentals) and `lag_24` (same-hour rentals one day earlier) are derived from `cnt` via `shift()`.
- **Cleaning**: rows with missing lag values (first 24 hours) are dropped; infinite values are replaced and dropped.
- **Final feature set (12 features)**: `lag_1`, `lag_24`, `temp`, `hum`, `windspeed`, `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `holiday`, `workingday`, `weather`.

### Train/test split
A **chronological 80/20 split** is used (`src/data_preparation.py:chronological_split`) to respect the time-series ordering:
- **Training**: 13,884 observations
- **Testing**: 3,471 observations

No shuffling is applied, so the model is evaluated on genuinely future data relative to training.

---

## Model Development

Two modeling strategies were implemented entirely from scratch (no scikit-learn regression solvers), using only NumPy for linear algebra.

### Linear Model

**File:** `src/linear_model.py`
**Method:** Multiple Linear Regression
**Numerical method:** Gaussian Elimination with Partial Pivoting

**Procedure:**
1. Standardize input features (`Standardizer`: zero mean, unit variance) and standardize the target (`TargetStandardizer`).
2. Build the design matrix by prepending an intercept column of ones.
3. Form the normal equations `A = XᵀX`, `b = Xᵀy`.
4. Apply a small ridge penalty (`ridge = 1e-6`) to the diagonal of `A` for numerical stability, excluding the intercept.
5. Solve `Aθ = b` using a custom Gaussian Elimination routine (`src/numerical_utils.py:gaussian_elimination`).
6. At prediction time, transform inputs with the fitted standardizer, compute `Xθ`, and inverse-transform back to the original `cnt` scale.

**Result:** The linear model achieves a test RMSE of approximately **96.74** and test R² of approximately **0.808**, explaining about 81% of the variance in hourly demand.

### Nonlinear Model

**File:** `src/nonlinear_model.py`
**Method:** Nonlinear Least Squares
**Numerical method:** Damped Gauss-Newton with Central Finite Differences

**Model form:**
```
ŷ = θ₀ + θ₁·lag₁ + θ₂·lag₂₄ + θ₃·temp + (remaining features · θ₆:)
    + θ₄ · exp(θ₅ · temp)
```

The model combines a linear component (intercept, both lags, temperature, and the remaining 9 features) with a genuinely nonlinear exponential term on temperature (`θ₄ · exp(θ₅ · temp)`).

**Procedure:**
1. Standardize inputs and target identically to the linear model.
2. Initialize parameters: intercept = mean of scaled target; lag coefficients = 0.35; temperature coefficient = 0.0; exponential amplitude = 0.10; exponential rate = 1.0.
3. At each iteration:
   - Compute residuals `r = y − ŷ`.
   - Approximate the Jacobian `J` using central finite differences (`step = 1e-5·(1 + |θⱼ|)`).
   - Solve the damped normal equations `(JᵀJ + damping·I)δ = Jᵀr` via Gaussian Elimination.
   - Accept the step only if it reduces the sum of squared errors; otherwise increase damping (Levenberg–Marquardt-style safeguard).
   - Decrease damping on accepted steps; stop on convergence (`||δ|| < tolerance` or negligible improvement).
4. Inverse-transform predictions to the original scale.

**Result:** The nonlinear model converges (typically within ~40 iterations) and achieves a test RMSE of approximately **96.73**, marginally edging out the linear model.

### Key implementation note (bug fixed during development)
Initially, `temp` appeared **only** inside the exponential term (`θ·exp(rate·temp)`) with no separate linear coefficient, and the exponential rate was initialized so small (`0.10`) that `exp(0.10·temp)` was nearly linear over the standardized temperature range. Gauss-Newton then collapsed the exponential amplitude toward zero, making the nonlinear model collapse into an identical linear fit — both models produced the same predictions and metrics. The fix gave `temp` its own linear coefficient and initialized the exponential rate to `1.0` so the exponential term adds real curvature, allowing the two models to genuinely differ.

---

## Conclusion

### Which model is best?

**Nonlinear Regression**, by a narrow margin.

On the held-out chronological test set:

| Metric | Linear Regression | Nonlinear Regression |
|---|---|---|
| Test RMSE | ~96.74 | **~96.73** |
| Test MAE | ~63.15 | ~63.22 |
| Test R² | ~0.8077 | ~0.8078 |

The nonlinear model achieves the lowest test RMSE, so per the project's selection criterion (`main.py:133`), it is declared the better model. However, the gap is small (~0.01 RMSE), meaning both models capture the dominant linear structure of demand (driven primarily by `lag_1`, `lag_24`, and temperature), and the exponential term contributes only a modest refinement.

A separate observation: both models rely on `lag_1` and `lag_24`, which are derived from the target `cnt` itself. These lag features are powerful predictors but require already-known rental counts at prediction time, so they inflate performance and partially mask differences between the two strategies. For a true "forecast tomorrow" deployment, lags would need to be replaced with externally available features.

### Reproducibility with confidence level

The project reports an **Estimated Reproducibility Confidence of 85%** (`main.py:611`).

**Basis:**
- Both models use **deterministic numerical methods** (Gaussian Elimination with partial pivoting; Damped Gauss-Newton with fixed damping schedule and tolerance).
- The data split is **fixed and chronological** (no random shuffling, no random seed dependence).
- Given the same dataset (`hour.csv`), source code, model settings (ridge, max iterations, tolerance, damping), and compatible software environment (NumPy/Python versions), repeated runs produce consistent results — verified in-app by retraining both models and confirming predictions and metrics match within tolerance (`linear_match`, `nonlinear_match`, `linear_metrics_match`, `nonlinear_metrics_match`).

**Caveats (why 85%, not 100%):**
- Minor differences may arise from software/library versions, floating-point behavior across platforms, or streamlit caching.
- The estimate is a heuristic, not a statistically measured probability.

---

## References

1. Fanaee-T, H., & Gama, J. (2013). *Bike Sharing Dataset*. UCI Machine Learning Repository. https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset 
2. Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing* (3rd ed.). Cambridge University Press. (Gaussian Elimination with partial pivoting; Levenberg–Marquardt damping.)
3. Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer. (Gauss–Newton and damped least squares for nonlinear least-squares problems.)
4. Streamlit. https://streamlit.io/ (Interactive application framework.)
5. NumPy documentation. https://numpy.org/doc/ (Array operations and linear algebra routines.)
