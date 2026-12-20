"""Check every dataset, report correlations and save the ground truth."""
import json
import numpy as np
import pandas as pd
from data_generator import ROOT, LEVELS, FEATURES, TRUE_COEF, INTERCEPT, N_REPS

def main():
    group = np.arange(30) // 6
    upper = np.triu(np.ones((30, 30), bool), 1)
    same = group[:, None] == group[None, :]
    rows = []
    for level, rho in LEVELS.items():
        for rep in range(1, N_REPS + 1):
            df = pd.read_csv(ROOT / "data" / f"{level}_correlation" / f"{level}_{rep}.csv")
            assert df.shape == (200, 31) and np.isfinite(df.to_numpy()).all()
            c = df[FEATURES].corr().to_numpy()
            rows.append(dict(condition=level, target_rho=rho, repetition=rep,
                             within_group=c[upper & same].mean(),
                             between_group_abs=np.abs(c[upper & ~same]).mean(),
                             condition_number=np.linalg.cond(c)))
    out = ROOT / "results" / "correlation_reports"
    out.mkdir(parents=True, exist_ok=True)
    rep_df = pd.DataFrame(rows)
    rep_df.to_csv(out / "correlation_by_dataset.csv", index=False)
    summary = rep_df.drop(columns="repetition").groupby("condition", sort=False).mean()
    summary.to_csv(out / "correlation_summary.csv")
    gt = ROOT / "results" / "ground_truth"
    gt.mkdir(parents=True, exist_ok=True)
    (gt / "ground_truth.json").write_text(json.dumps(
        dict(intercept=INTERCEPT, noise_sd=1.0, coefficients=TRUE_COEF), indent=2))
    print(summary.round(3))

if __name__ == "__main__":
    main()
