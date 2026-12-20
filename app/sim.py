"""Simulation and model-fitting helpers shared by every tab.

Reuses the study's own definitions from src/data_generator.py, so the app and
the 75-dataset experiment describe exactly the same true model.
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_generator import FEATURES, TRUE_COEF, INTERCEPT, LEVELS  # noqa: E402

P = len(FEATURES)
BETA = np.array([TRUE_COEF.get(f, 0.0) for f in FEATURES])
TRUE_IDX = np.flatnonzero(BETA)
LINEAR = ["OLS", "Ridge", "Lasso", "ElasticNet"]

# Validated categorical palette, fixed order: a model keeps its colour everywhere.
COLORS = {"OLS": "#257de0", "Ridge": "#f47230", "Lasso": "#00b894",
          "ElasticNet": "#f2a600", "RandomForest": "#ee7fac"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def make_X(n, rho, rng):
    """Five blocks of six features; corr = rho inside a block, 0 between blocks.
    Draw order matches src/data_generator.py, so the same seed gives the same X."""
    X = np.zeros((n, P))
    for g in range(5):
        shared = rng.normal(0, 1, n)
        for j in range(6):
            X[:, g * 6 + j] = np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(0, 1, n)
    return X


def simulate(n=200, rho=0.5, noise=1.0, seed=42, beta=BETA):
    """Returns X, y. With noise=1 this reproduces the study's datasets exactly."""
    rng = np.random.default_rng(seed)
    X = make_X(n, rho, rng)
    y = INTERCEPT + X @ beta + rng.normal(0, noise, n)
    return X, y


def _standardize(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def make_model(name, alpha=None, l1_ratio=0.5):
    if name == "OLS":
        return LinearRegression()
    if name == "Ridge":
        return Ridge(alpha=alpha)
    if name == "Lasso":
        return Lasso(alpha=alpha, max_iter=20000)
    if name == "ElasticNet":
        return ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=20000)
    raise ValueError(name)


def fit_linear(X, y, name, alpha=None, l1_ratio=0.5):
    """Fit on standardized X (as in the study) and return (coef on original scale, intercept)."""
    Z, mu, sd = _standardize(X)
    m = make_model(name, alpha, l1_ratio).fit(Z, y)
    b = m.coef_ / sd
    return b, m.intercept_ - mu @ b


# Alpha grids. Ridge's alpha is on a different scale from Lasso's in scikit-learn
# (sum vs mean of squared errors), so each model gets its own grid.
GRIDS = {"Ridge": np.logspace(-2, 3.5, 30), "Lasso": np.logspace(-3.5, 0.3, 30),
         "ElasticNet": np.logspace(-3.5, 0.5, 30)}


def cv_alpha(X, y, name, rule="min", l1_ratio=0.5, folds=5, seed=42):
    """Choose alpha by K-fold CV. rule='min' takes the lowest CV error;
    rule='1se' takes the strongest penalty within one standard error of it."""
    grid = GRIDS[name]
    err = np.zeros((folds, len(grid)))
    for k, (tr, va) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        for j, a in enumerate(grid):
            b, c = fit_linear(X[tr], y[tr], name, a, l1_ratio)
            err[k, j] = np.mean((y[va] - X[va] @ b - c) ** 2)
    mean, se = err.mean(0), err.std(0, ddof=1) / np.sqrt(folds)
    best = int(np.argmin(mean))
    if rule == "1se":
        ok = np.flatnonzero(mean <= mean[best] + se[best])
        best = int(ok.max())  # grids are increasing, so max index = strongest penalty
    return float(grid[best]), grid, mean, se


def selection_scores(b, truth=BETA, tol=1e-8):
    sel = np.abs(b) > tol
    real = truth != 0
    tp = int((sel & real).sum())
    return dict(selected=int(sel.sum()), precision=tp / max(sel.sum(), 1),
                recall=tp / max(real.sum(), 1), F1=2 * tp / (sel.sum() + real.sum()))


def fit_all(X, y, alphas, l1_ratio, Xte=None, yte=None, with_rf=True, truth=BETA):
    """Fit OLS/Ridge/Lasso/ElasticNet at the given alphas (+ optional RandomForest).
    Returns {model: dict(coef, test_RMSE, coef_RMSE, selection scores)}."""
    out = {}
    for name in LINEAR:
        b, c = fit_linear(X, y, name, alphas.get(name), l1_ratio)
        row = dict(coef=b, coef_RMSE=float(np.sqrt(np.mean((b - truth) ** 2))))
        if Xte is not None:
            row["test_RMSE"] = float(np.sqrt(np.mean((yte - Xte @ b - c) ** 2)))
        row.update(selection_scores(b, truth))
        out[name] = row
    if with_rf and Xte is not None:
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=0.5,
                                   random_state=42, n_jobs=-1).fit(X, y)
        out["RandomForest"] = dict(test_RMSE=float(np.sqrt(np.mean((yte - rf.predict(Xte)) ** 2))),
                                   importance=rf.feature_importances_)
    return out


def condition_number(X):
    return float(np.linalg.cond(np.corrcoef(X, rowvar=False)))


def vif(X):
    """Variance inflation factor per column = diagonal of the inverse correlation matrix."""
    C = np.corrcoef(X, rowvar=False)
    return np.diag(np.linalg.pinv(C))
