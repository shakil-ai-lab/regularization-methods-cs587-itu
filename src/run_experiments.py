"""Fit five models on all 75 datasets. Resumable: finished datasets are skipped."""
import warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from data_generator import ROOT, LEVELS, FEATURES, TRUE_COEF, N_REPS

ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
L1_RATIOS = [0.2, 0.5, 0.8, 0.9, 0.95, 0.99]
MODELS = {
    "OLS": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"model__alpha": [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 100]}),
    "Lasso": (Lasso(max_iter=50000), {"model__alpha": ALPHAS}),
    "ElasticNet": (ElasticNet(max_iter=50000),
                   {"model__alpha": ALPHAS, "model__l1_ratio": L1_RATIOS}),
    "RandomForest": (RandomForestRegressor(random_state=42),
                     {"model__n_estimators": [100], "model__max_depth": [3, 5, None],
                      "model__min_samples_leaf": [2, 4], "model__max_features": [0.5, 1.0]}),
}

def run_experiment(df, name):
    X, y = df[FEATURES], df["Y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    cv = KFold(5, shuffle=True, random_state=42)
    truth = np.array([TRUE_COEF.get(f, 0.0) for f in FEATURES])
    pred, coef, imp = [], [], []
    for model_name, (estimator, grid) in MODELS.items():
        steps = [("model", estimator)]
        if model_name != "RandomForest":
            steps.insert(0, ("scaler", StandardScaler()))
        search = GridSearchCV(Pipeline(steps), grid, cv=cv,
                              scoring="neg_mean_squared_error", n_jobs=-1).fit(Xtr, ytr)
        best = search.best_estimator_
        p = best.predict(Xte)
        pred.append(dict(dataset=name, model=model_name,
                         train_RMSE=np.sqrt(mean_squared_error(ytr, best.predict(Xtr))),
                         test_RMSE=np.sqrt(mean_squared_error(yte, p)),
                         test_MAE=mean_absolute_error(yte, p), test_R2=r2_score(yte, p),
                         best_params=str(search.best_params_)))
        if model_name == "RandomForest":
            r = permutation_importance(best, Xte, yte, n_repeats=10, random_state=42,
                                       scoring="neg_mean_squared_error")
            imp = [dict(dataset=name, feature=f, importance_mean=m, importance_std=s)
                   for f, m, s in zip(FEATURES, r.importances_mean, r.importances_std)]
        else:
            b = best.named_steps["model"].coef_ / best.named_steps["scaler"].scale_
            coef += [dict(dataset=name, model=model_name, feature=f,
                          estimated_coefficient=e, true_coefficient=t)
                     for f, e, t in zip(FEATURES, b, truth)]
    return {"prediction": pred, "coefficient": coef, "rf_importance": imp}

def main():
    warnings.filterwarnings("ignore")
    parts = ROOT / "results" / "metrics" / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    names = [f"{l}_{r}" for l in LEVELS for r in range(1, N_REPS + 1)]
    for name in names:
        if (parts / f"{name}_rf_importance.csv").exists():
            continue
        level = name.split("_")[0]
        df = pd.read_csv(ROOT / "data" / f"{level}_correlation" / f"{name}.csv")
        for kind, rows in run_experiment(df, name).items():
            pd.DataFrame(rows).to_csv(parts / f"{name}_{kind}.csv", index=False)
        print("done", name, flush=True)
    for kind in ["prediction", "coefficient", "rf_importance"]:
        pd.concat([pd.read_csv(parts / f"{n}_{kind}.csv") for n in names]).to_csv(
            ROOT / "results" / "metrics" / f"{kind}_results.csv", index=False)
    print("ALL COMPLETE")

if __name__ == "__main__":
    main()
