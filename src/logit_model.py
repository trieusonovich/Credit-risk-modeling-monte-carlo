"""
Step 1 - Logistic regression for the yearly probability of default.

The model is estimated on a client-year panel: each client contributes one row
per loan year until default (a client who defaults in year k has no rows after k).
The fitted probability is therefore the conditional (hazard) probability h_k,
i.e. the probability of default in year k given survival up to year k.

From the coefficients we then compute, for every client:
    h_k = sigmoid(z_i + year effect_k)          (year 5 shares the year-1 baseline)
    P_k = h_k * (1 - h_1) * ... * (1 - h_{k-1})  (unconditional PD in year k)
    PD  = P_1 + ... + P_5

Outputs:
    results/logit_coefficients.csv
    results/client_pd.csv
    images/odds_ratios.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

# Standardisation constants used to build the z-scored features (same as in the Excel model)
STANDARDISE = {
    "credit_score_z":   ("credit_score", 680, 70),
    "income_z":         ("log_income", 5.7, 0.5),       # natural log of annual income
    "dti_z":            ("dti", 0.2857, 0.16),
    "years_employed_z": ("years_employed", 10, 9),
    "lti_z":            ("lti", 0.9, 0.35),
    "log_balance_z":    ("log_avg_balance", 4.3, 0.9),
    "transactions_z":   ("monthly_transactions", 17, 8),
}
DUMMIES = {  # base categories: middle_aged, high_school, year 1
    "age_student":            ("age_group_code", "student"),
    "age_young_professional": ("age_group_code", "young_professional"),
    "age_senior":             ("age_group_code", "senior"),
    "edu_bachelor":           ("education_code", "bachelor"),
    "edu_postgraduate":       ("education_code", "postgraduate"),
}
YEAR_DUMMIES = ["year_2", "year_3", "year_4"]  # year 5 was not significant -> same as year 1

LABELS = {
    "credit_score_z": "Credit score", "income_z": "Income", "dti_z": "Debt-to-income (DTI)",
    "years_employed_z": "Years employed", "lti_z": "Loan-to-income (LTI)",
    "log_balance_z": "Log average balance", "transactions_z": "Monthly transactions",
    "age_student": "Students (vs middle-aged)", "age_young_professional": "Young professionals (vs middle-aged)",
    "age_senior": "Seniors (vs middle-aged)", "edu_bachelor": "Bachelor's (vs high school)",
    "edu_postgraduate": "Postgraduate (vs high school)",
    "year_2": "Year 2 (vs year 1)", "year_3": "Year 3 (vs year 1)", "year_4": "Year 4 (vs year 1)",
}


def fit_logit(panel: pd.DataFrame):
    y = panel["default"]
    X = sm.add_constant(panel.drop(columns=["client_id", "year", "default"]))
    return sm.Logit(y, X).fit(disp=False), X, y


def auc(y_true, score) -> float:
    """ROC AUC via the Mann-Whitney rank formula."""
    y_true = np.asarray(y_true)
    ranks = rankdata(score)
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    return (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def client_features(clients: pd.DataFrame) -> pd.DataFrame:
    df = clients.assign(log_income=np.log(clients["annual_income"]))
    feats = pd.DataFrame(index=clients.index)
    for name, (col, mu, sd) in STANDARDISE.items():
        feats[name] = (df[col] - mu) / sd
    for name, (col, level) in DUMMIES.items():
        feats[name] = (df[col] == level).astype(int)
    return feats


def yearly_pd(clients: pd.DataFrame, params: pd.Series) -> pd.DataFrame:
    """Hazard h_k and unconditional P_k for years 1-5."""
    feats = client_features(clients)
    z = params["const"] + feats[list(STANDARDISE) + list(DUMMIES)] @ params[list(STANDARDISE) + list(DUMMIES)]
    year_effect = [0.0, params["year_2"], params["year_3"], params["year_4"], 0.0]
    h = np.column_stack([1 / (1 + np.exp(-(z + b))) for b in year_effect])
    survival = np.cumprod(np.column_stack([np.ones(len(h)), 1 - h[:, :-1]]), axis=1)
    P = h * survival
    out = pd.DataFrame(P, columns=[f"P{k}" for k in range(1, 6)], index=clients.index)
    out.insert(0, "client_id", clients["client_id"])
    out["PD"] = P.sum(axis=1)
    return out


def plot_odds_ratios(table: pd.DataFrame, path: Path) -> None:
    t = table.drop(index="const").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axvline(1, color="#666666", lw=1, ls="--")
    ax.hlines(range(len(t)), t["ci_low_or"], t["ci_high_or"], color="#257de0", lw=2)
    ax.plot(t["odds_ratio"], range(len(t)), "o", color="#257de0", ms=7, mec="white", mew=1.5)
    for i, v in enumerate(t["odds_ratio"]):
        ax.annotate(f"{v:.2f}", (t["ci_high_or"].iloc[i], i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(len(t)), [LABELS[v] for v in t.index], fontsize=9, color="#191919")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([0.4, 0.6, 0.8, 1, 1.5, 2], ["0.4", "0.6", "0.8", "1", "1.5", "2"])
    ax.set_xlabel("Odds ratio of default (log scale, 95% CI)", color="#666666")
    ax.set_title("Logit model: effect on the yearly odds of default", loc="left", color="#191919", pad=16)
    ax.set_xlim(0.38, 2.3)
    ax.text(0, 1.01, "Odds ratio < 1 lowers the risk, > 1 raises it", transform=ax.transAxes,
            fontsize=8, color="#666666")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)

    panel = pd.read_csv(DATA / "logit_panel.csv")
    model, X, y = fit_logit(panel)
    print(model.summary())

    ci = model.conf_int()
    table = pd.DataFrame({
        "coefficient": model.params, "std_error": model.bse, "z": model.tvalues, "p_value": model.pvalues,
        "odds_ratio": np.exp(model.params), "ci_low_or": np.exp(ci[0]), "ci_high_or": np.exp(ci[1]),
    })
    table.index.name = "variable"
    table.round(6).to_csv(RESULTS / "logit_coefficients.csv")
    print(f"\nObservations (client-years): {len(panel):,}   defaults: {int(y.sum()):,}")
    print(f"In-sample AUC (client-year level): {auc(y, model.predict(X)):.4f}")

    # Yearly PD for every client
    clients = pd.read_excel(DATA / "credit_risk_data.xlsx", sheet_name="clients")
    # The Excel model used coefficients rounded to 4 decimals; we do the same so the numbers match.
    pd_table = yearly_pd(clients, model.params.round(4))
    pd_table.to_csv(RESULTS / "client_pd.csv", index=False)

    stored = clients[[f"P{k}" for k in range(1, 6)]].values
    diff = np.abs(pd_table[[f"P{k}" for k in range(1, 6)]].values - stored).max()
    print(f"Max |P_k (Python) - P_k (dataset)|: {diff:.2e}")
    print(f"Mean 5-year PD: {pd_table['PD'].mean():.4%}   actual default rate: {clients['default_flag'].mean():.4%}")
    print(f"In-sample AUC (client level, PD vs default within 5 years): {auc(clients['default_flag'], pd_table['PD']):.4f}")

    plot_odds_ratios(table, IMAGES / "odds_ratios.png")
    print("\nSaved: results/logit_coefficients.csv, results/client_pd.csv, images/odds_ratios.png")


if __name__ == "__main__":
    main()
