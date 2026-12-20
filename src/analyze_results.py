"""Summary tables, selection stability, paired tests and figures."""
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from data_generator import ROOT, LEVELS, TRUE_COEF

M = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"
ORDER = list(LEVELS)

def load(kind):
    d = pd.read_csv(M / f"{kind}_results.csv")
    d["condition"] = d.dataset.str.split("_").str[0]
    return d

def plot(series, ylabel, filename):
    t = series.unstack().reindex(ORDER)
    ax = t.plot(marker="o", figsize=(7, 4))
    ax.set_xticks(range(3), ["low (0.10)", "moderate (0.50)", "high (0.90)"])
    ax.set(xlabel="Correlation level", ylabel=ylabel)
    plt.tight_layout()
    plt.savefig(FIG / filename, dpi=200)
    plt.close()

def save(table, name):
    table.to_csv(M / f"{name}.csv")
    print(f"\n== {name}\n{table.round(3).to_string()}")

def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pred, coef, imp = load("prediction"), load("coefficient"), load("rf_importance")
    keys = ["condition", "model"]
    save(pred.groupby(keys)[["train_RMSE", "test_RMSE", "test_MAE", "test_R2"]]
         .agg(["mean", "std"]), "summary_prediction")
    plot(pred.groupby(keys).test_RMSE.mean(), "Mean test RMSE", "test_rmse.png")

    coef["sq"] = (coef.estimated_coefficient - coef.true_coefficient) ** 2
    coef["group"] = np.where(coef.true_coefficient != 0, "relevant", "irrelevant")
    err = lambda by: np.sqrt(coef.groupby(by + ["dataset"]).sq.mean()).groupby(by).mean()
    save(pd.concat([err(keys).rename("all"), err(keys + ["group"]).unstack()], axis=1),
         "summary_coefficient_error")
    plot(err(keys), "Mean coefficient RMSE", "coefficient_rmse.png")
    var = coef.groupby(keys + ["feature", "group"]).estimated_coefficient.std()
    save(var.groupby(keys + ["group"]).mean().unstack(), "summary_coefficient_variation")

    sel_rows, stab, freq = [], [], []
    truth = set(TRUE_COEF)
    sparse = coef[coef.model.isin(["Lasso", "ElasticNet"])]
    for (cond, model), g in sparse.groupby(keys):
        sets = []
        for ds, d in g.groupby("dataset"):
            s = set(d.feature[d.estimated_coefficient.abs() > 1e-8])
            sets.append(s)
            tp = len(s & truth)
            sel_rows.append(dict(condition=cond, model=model, dataset=ds, count=len(s),
                                 precision=tp / max(len(s), 1), recall=tp / 5,
                                 F1=2 * tp / (len(s) + 5)))
        stab.append(dict(condition=cond, model=model, jaccard=np.mean(
            [len(a & b) / max(len(a | b), 1) for a, b in combinations(sets, 2)])))
        for f in g.feature.unique():
            freq.append(dict(condition=cond, model=model, feature=f,
                             frequency=np.mean([f in s for s in sets])))
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(M / "feature_selection_results.csv", index=False)
    save(sel.groupby(keys)[["count", "precision", "recall", "F1"]].mean()
         .join(pd.DataFrame(stab).set_index(keys)), "summary_selection")
    pd.DataFrame(freq).to_csv(M / "selection_frequency.csv", index=False)
    plot(sel.groupby(keys).F1.mean(), "Mean F1 of selection", "selection_f1.png")

    top = imp.sort_values("importance_mean", ascending=False).groupby("dataset").head(5)
    share = top.feature.isin(truth).groupby(top.condition).mean().reindex(ORDER)
    save(share.to_frame("true_features_in_top5"), "summary_rf_importance")
    plot(pd.concat({"RandomForest": share}, axis=1).stack(),
         "Share of true features in top 5", "rf_top5.png")

    tests = []
    for cond in ORDER:
        p = pred[pred.condition == cond].pivot(index="dataset", columns="model",
                                               values="test_RMSE")
        for a, b in combinations(p.columns, 2):
            tests.append(dict(condition=cond, model_a=a, model_b=b,
                              mean_difference=(p[a] - p[b]).mean(),
                              p_value=wilcoxon(p[a], p[b]).pvalue))
    t = pd.DataFrame(tests)
    # Holm correction across all comparisons
    order = t.p_value.sort_values().index
    adj = np.maximum.accumulate(t.p_value[order].to_numpy() * np.arange(len(t), 0, -1))
    t.loc[order, "p_holm"] = np.minimum(adj, 1)
    save(t.set_index(["condition", "model_a", "model_b"]), "paired_tests")
    print("\nBest parameters\n", pred.groupby(["model", "best_params"]).size()
          .groupby("model").nlargest(4).to_string())

if __name__ == "__main__":
    main()
