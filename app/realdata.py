"""Tab 5: real data. Preprocessing, collinearity diagnosis, CV prediction,
bootstrap stability, and semi-synthetic mode (real X, known coefficients)."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sim import LINEAR, selection_scores

MAX_ROWS = 5000
MAX_LEVELS = 20


def load_example():
    """sklearn's diabetes data (442 patients, 10 features; s1 and s2 correlate at about 0.9)."""
    from sklearn.datasets import load_diabetes
    df = load_diabetes(as_frame=True, scaled=False).frame
    return df.rename(columns={"target": "disease_progression"})


def prepare(df, target, features, seed=0):
    """Turn a raw table into a numeric X and y. Returns X (DataFrame), y, notes, warnings."""
    notes, warns = [], []
    y = pd.to_numeric(df[target], errors="coerce")
    keep = y.notna()
    if (~keep).sum():
        notes.append(f"Dropped {(~keep).sum()} rows where the target is missing or not numeric.")
    df, y = df.loc[keep, features], y[keep]
    if y.nunique() <= 10:
        warns.append(f"The target has only {y.nunique()} distinct values: it looks like a classification "
                     "label. These models are regressions, so treat the results with caution.")
    parts = []
    for c in features:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(int)
        if pd.api.types.is_datetime64_any_dtype(s):
            notes.append(f"Dropped `{c}`: date/time column."); continue
        if pd.api.types.is_numeric_dtype(s):
            if s.nunique(dropna=True) <= 1:
                notes.append(f"Dropped `{c}`: constant."); continue
            if pd.api.types.is_integer_dtype(s) and s.nunique() == len(s) and len(s) > 20:
                notes.append(f"Dropped `{c}`: every value is unique (looks like an ID)."); continue
            parts.append(s.astype(float).rename(c))
        else:
            k = s.nunique(dropna=True)
            if k > MAX_LEVELS or k <= 1:
                notes.append(f"Dropped `{c}`: text column with {k} distinct values (one-hot limit {MAX_LEVELS}).")
                continue
            parts.append(pd.get_dummies(s.astype("string"), prefix=c, drop_first=True, dtype=float))
            notes.append(f"One-hot encoded `{c}` ({k} categories → {k - 1} columns).")
    if not parts:
        raise ValueError("No usable feature columns are left after preprocessing.")
    X = pd.concat(parts, axis=1)
    miss = int(X.isna().sum().sum())
    if miss:
        X = X.fillna(X.median())
        notes.append(f"Filled {miss} missing feature values with the column median.")
    const = X.columns[X.nunique() <= 1]
    if len(const):
        X = X.drop(columns=const)
    if len(X) > MAX_ROWS:
        idx = np.random.default_rng(seed).choice(len(X), MAX_ROWS, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
        notes.append(f"Randomly sampled {MAX_ROWS} rows to keep the app responsive.")
    if X.shape[1] < 2 or len(X) < 30:
        raise ValueError("Need at least 2 features and 30 rows after preprocessing.")
    if X.shape[1] >= len(X):
        warns.append("There are more features than rows: OLS is not identifiable, so regularization is essential.")
    return X.reset_index(drop=True), y.to_numpy(float), notes, warns


def diagnose(X):
    C = X.corr().to_numpy()
    vif = np.diag(np.linalg.pinv(C))
    iu = np.triu_indices_from(C, 1)
    pairs = pd.DataFrame({"feature_a": X.columns[iu[0]], "feature_b": X.columns[iu[1]], "r": C[iu]})
    pairs = pairs.reindex(pairs.r.abs().sort_values(ascending=False).index).head(10)
    return dict(corr=C, vif=pd.Series(vif, index=X.columns).sort_values(ascending=False),
                cond=float(np.linalg.cond(C)), pairs=pairs.reset_index(drop=True))


def _grid(Z, y, top=1.0, num=40):
    amax = np.max(np.abs(Z.T @ (y - y.mean()))) / len(y)
    return np.geomspace(amax * 1e-3, amax * top, num)


def models_cv(Z, y, l1_ratio=0.5):
    """Self-tuning versions of each linear model (inner CV picks alpha)."""
    cv = KFold(5, shuffle=True, random_state=42)
    return {"OLS": LinearRegression(),
            "Ridge": RidgeCV(alphas=np.logspace(-3, 4, 60)),
            "Lasso": LassoCV(alphas=_grid(Z, y), cv=cv, max_iter=20000),
            "ElasticNet": ElasticNetCV(alphas=_grid(Z, y, 1 / l1_ratio), l1_ratio=l1_ratio, cv=cv, max_iter=20000)}


def cv_prediction(X, y, l1_ratio=0.5):
    """Outer 5-fold CV of every model (alpha tuned inside each training fold)."""
    Z = StandardScaler().fit_transform(X)
    rows = []
    models = models_cv(Z, y, l1_ratio)
    models["RandomForest"] = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5,
                                                   random_state=42, n_jobs=-1)
    for name, est in models.items():
        r = cross_validate(make_pipeline(StandardScaler(), est), X, y,
                           cv=KFold(5, shuffle=True, random_state=0),
                           scoring=("neg_root_mean_squared_error", "r2"))
        rows.append(dict(model=name, RMSE=-r["test_neg_root_mean_squared_error"].mean(),
                         RMSE_sd=r["test_neg_root_mean_squared_error"].std(),
                         R2=r["test_r2"].mean(), R2_sd=r["test_r2"].std()))
    return pd.DataFrame(rows)


def tuned_alphas(X, y, l1_ratio=0.5):
    Z = StandardScaler().fit_transform(X)
    return {n: float(m.fit(Z, y).alpha_) for n, m in models_cv(Z, y, l1_ratio).items() if n != "OLS"}


def _fixed(name, alpha, l1_ratio):
    return {"OLS": LinearRegression(), "Ridge": Ridge(alpha=alpha or 1.0),
            "Lasso": Lasso(alpha=alpha or 0.1, max_iter=20000),
            "ElasticNet": ElasticNet(alpha=alpha or 0.1, l1_ratio=l1_ratio, max_iter=20000)}[name]


def bootstrap(X, y, alphas, l1_ratio=0.5, B=50, seed=0):
    """Refit each model on B bootstrap resamples. Coefficients are on the standardized
    scale (one SD change in the feature), so features with different units compare fairly."""
    Z = StandardScaler().fit_transform(X)
    rng = np.random.default_rng(seed)
    out = {m: np.zeros((B, Z.shape[1])) for m in LINEAR}
    for b in range(B):
        idx = rng.integers(0, len(y), len(y))
        for m in LINEAR:
            out[m][b] = _fixed(m, alphas.get(m), l1_ratio).fit(Z[idx], y[idx]).coef_
    return out


def stability_table(boot, columns):
    rows = []
    for m, B in boot.items():
        sign = np.sign(np.median(B, 0))
        for j, c in enumerate(columns):
            nz = np.abs(B[:, j]) > 1e-8
            flips = np.mean((np.sign(B[:, j]) != sign[j]) & nz) if sign[j] != 0 else np.mean(nz)
            rows.append(dict(model=m, feature=c, mean=B[:, j].mean(), sd=B[:, j].std(ddof=1),
                             selected=nz.mean(), sign_flips=flips))
    return pd.DataFrame(rows)


def pick_true(X, k, mode, manual=(), seed=0):
    cols = list(X.columns)
    if mode == "manual":
        return [cols.index(c) for c in manual]
    if mode == "most correlated":
        # one feature from each of the most correlated pairs; its partner stays a noise feature
        C = np.abs(X.corr().to_numpy()); np.fill_diagonal(C, 0)
        chosen, used = [], set()
        for flat in np.argsort(C, axis=None)[::-1]:
            a, b = divmod(int(flat), C.shape[0])
            if a in used or b in used:
                continue
            chosen.append(a); used.update((a, b))
            if len(chosen) == k:
                break
        rest = [j for j in range(len(cols)) if j not in used]
        return chosen + rest[: k - len(chosen)]
    return list(np.random.default_rng(seed).choice(len(cols), k, replace=False))


def semi_synthetic(X, true_idx, r2=0.8, reps=20, l1_ratio=0.5, seed=0, progress=None):
    """Keep the real X, invent y = Zβ + noise with known β, and rerun the study."""
    Z = StandardScaler().fit_transform(X)
    rng = np.random.default_rng(seed)
    beta = np.zeros(Z.shape[1])
    beta[true_idx] = rng.uniform(1, 3, len(true_idx)) * rng.choice([-1, 1], len(true_idx))
    signal = Z @ beta
    noise_sd = np.sqrt(signal.var() * (1 - r2) / r2)
    rows, sel = [], {m: np.zeros(Z.shape[1]) for m in ["Lasso", "ElasticNet"]}
    for r in range(reps):
        y = 10 + signal + rng.normal(0, noise_sd, len(signal))
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=r)
        for name, est in models_cv(Z[tr], y[tr], l1_ratio).items():
            est.fit(Z[tr], y[tr])
            b = est.coef_
            row = dict(rep=r, model=name, coef_RMSE=float(np.sqrt(np.mean((b - beta) ** 2))),
                       test_RMSE=float(np.sqrt(np.mean((y[te] - est.predict(Z[te])) ** 2))))
            row.update(selection_scores(b, beta))
            rows.append(row)
            if name in sel:
                sel[name] += (np.abs(b) > 1e-8) / reps
        if progress:
            progress((r + 1) / reps)
    return pd.DataFrame(rows), beta, sel, noise_sd
