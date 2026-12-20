"""Generate the 75 synthetic datasets plus one pilot."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEVELS = {"low": 0.10, "moderate": 0.50, "high": 0.90}
FEATURES = [f"X{i}" for i in range(1, 31)]
TRUE_COEF = {"X1": 3.0, "X7": 2.0, "X13": -2.0, "X19": 1.5, "X25": -3.0}
INTERCEPT, N_REPS = 5.0, 25

def generate_dataset(n_samples=200, rho=0.10, random_state=42):
    rng = np.random.default_rng(random_state)
    X = np.zeros((n_samples, 30))
    for group in range(5):
        shared = rng.normal(0, 1, n_samples)
        for j in range(6):
            noise = rng.normal(0, 1, n_samples)
            X[:, group * 6 + j] = np.sqrt(rho) * shared + np.sqrt(1 - rho) * noise
    beta = np.array([TRUE_COEF.get(f, 0.0) for f in FEATURES])
    y = INTERCEPT + X @ beta + rng.normal(0, 1, n_samples)
    df = pd.DataFrame(X, columns=FEATURES)
    df["Y"] = y
    return df

def main():
    pilot = ROOT / "data" / "pilot"
    pilot.mkdir(parents=True, exist_ok=True)
    generate_dataset().to_csv(pilot / "pilot_dataset.csv", index=False)
    meta = []
    for level, rho in LEVELS.items():
        folder = ROOT / "data" / f"{level}_correlation"
        folder.mkdir(parents=True, exist_ok=True)
        for rep in range(1, N_REPS + 1):
            seed = 999 + rep
            name = f"{level}_{rep}"
            generate_dataset(200, rho, seed).to_csv(folder / f"{name}.csv", index=False)
            meta.append(dict(dataset=name, condition=level, target_rho=rho, seed=seed))
    pd.DataFrame(meta).to_csv(ROOT / "data" / "experiment_metadata.csv", index=False)
    print("Saved 75 datasets and 1 pilot")

if __name__ == "__main__":
    main()
