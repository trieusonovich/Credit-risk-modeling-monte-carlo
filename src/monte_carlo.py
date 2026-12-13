"""
Step 2 - Monte Carlo simulation of the portfolio loss distribution.

Each client i has an unconditional probability of default in year k, P_ik (from the
logit model), and a loss if default happens in year k, x_ik (after recovering 70% of
the collateral). In every simulation each client draws u ~ U(0, 1) and is placed
into a year with the cumulative probabilities C_ik = P_i1 + ... + P_ik:

    u < C_i1            -> default in year 1
    C_i1 <= u < C_i2    -> default in year 2
    ...
    u >= C_i5           -> no default within 5 years (loss = 0)

The portfolio loss of the simulation is the sum of the client losses. Defaults are
assumed independent across clients.

Outputs:
    results/mc_summary.csv          EL, VaR, ES, UL and comparison with the actual loss
    results/simulated_losses.csv    loss and number of defaults per simulation
    images/loss_distribution.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

N_SIMULATIONS = 10_000
SEED = 2028  # seed of the published run (results in data/credit_risk_data.xlsx and the Power BI report)
YEARS = range(1, 6)


def simulate(P: np.ndarray, x: np.ndarray, n_sims: int, seed: int):
    """Return the total loss and the number of defaults for each simulation."""
    rng = np.random.default_rng(seed)
    n = len(P)
    C = P.cumsum(axis=1)                                   # cumulative PD, years 1-5
    rows = np.arange(n)
    losses = np.empty(n_sims)
    defaults = np.empty(n_sims, dtype=int)
    for s in range(n_sims):
        u = rng.random(n)
        year_idx = (u[:, None] >= C).sum(axis=1)           # 0-4 = default in year 1-5, 5 = no default
        defaulted = year_idx < 5
        losses[s] = np.where(defaulted, x[rows, np.minimum(year_idx, 4)], 0.0).sum()
        defaults[s] = defaulted.sum()
    return losses, defaults


def risk_metrics(losses, defaults, P, x, clients) -> pd.DataFrame:
    """All money values in VND billion (inputs are in VND million)."""
    bn = 1_000
    el = (P * x).sum()
    exposure = clients["loan_amount"].sum()
    var95, var99, var999 = np.percentile(losses, [95, 99, 99.9])
    es95 = losses[losses >= var95].mean()
    es99 = losses[losses >= var99].mean()
    actual = clients["actual_loss"].sum()
    rows = [
        ("Number of clients", len(clients), ""),
        ("Loan portfolio S", exposure / bn, "VND bn"),
        ("Expected loss EL (analytical, sum of P*x)", el / bn, "VND bn"),
        ("EL / loan portfolio", el / exposure * 100, "%"),
        ("Number of simulations", len(losses), ""),
        ("Mean simulated loss", losses.mean() / bn, "VND bn"),
        ("Deviation of simulated mean from EL", (losses.mean() / el - 1) * 100, "%"),
        ("Standard deviation of loss", losses.std(ddof=1) / bn, "VND bn"),
        ("Standard deviation / EL", losses.std(ddof=1) / el * 100, "%"),
        ("5% quantile", np.percentile(losses, 5) / bn, "VND bn"),
        ("VaR 95%", var95 / bn, "VND bn"),
        ("VaR 99%", var99 / bn, "VND bn"),
        ("VaR 99.9%", var999 / bn, "VND bn"),
        ("Expected shortfall ES 95%", es95 / bn, "VND bn"),
        ("Expected shortfall ES 99%", es99 / bn, "VND bn"),
        ("Minimum", losses.min() / bn, "VND bn"),
        ("Maximum", losses.max() / bn, "VND bn"),
        ("Unexpected loss UL 95% = VaR 95% - EL", (var95 - el) / bn, "VND bn"),
        ("Unexpected loss UL 99% = VaR 99% - EL", (var99 - el) / bn, "VND bn"),
        ("VaR 99% / loan portfolio", var99 / exposure * 100, "%"),
        ("Actual loss", actual / bn, "VND bn"),
        ("Percentile rank of actual loss", (losses < actual).mean() * 100, "%"),
        ("Mean number of defaults per simulation", defaults.mean(), ""),
        ("Actual number of defaults", int(clients["default_flag"].sum()), ""),
    ]
    return pd.DataFrame(rows, columns=["metric", "value", "unit"])


def plot_distribution(losses, summary: pd.DataFrame, path: Path) -> None:
    t = losses / 1_000                                     # VND bn
    val = summary.set_index("metric")["value"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(t, bins=60, density=True, color="#b6d5f8", edgecolor="white", linewidth=0.8)
    grid = np.linspace(t.min(), t.max(), 400)
    ax.plot(grid, norm.pdf(grid, t.mean(), t.std(ddof=1)), color="#1757ac", lw=2)
    ax.annotate("Normal fit", (grid[90], norm.pdf(grid[90], t.mean(), t.std(ddof=1))),
                xytext=(-58, 0), textcoords="offset points", fontsize=8, color="#666666")

    ymax = ax.get_ylim()[1]
    markers = [
        ("Actual loss", val["Actual loss"], "#191919", "-."),
        ("EL", val["Expected loss EL (analytical, sum of P*x)"], "#191919", "--"),
        ("VaR 99%", val["VaR 99%"], "#dc3c3d", "-"),
        ("ES 99%", val["Expected shortfall ES 99%"], "#dc3c3d", ":"),
    ]
    for i, (label, v, color, ls) in enumerate(markers):
        ax.axvline(v, color=color, ls=ls, lw=1.5)
        ax.text(v, ymax * (0.97 - 0.08 * i), f" {label}\n {v:,.1f}", fontsize=8, color="#191919",
                va="top", ha="right" if label in ("Actual loss", "VaR 99%") else "left")
    ax.set_xlabel("Total portfolio loss over 5 years (VND bn)", color="#666666")
    ax.set_ylabel("Density", color="#666666")
    ax.set_title(f"Portfolio loss distribution - {len(t):,} Monte Carlo simulations", loc="left", color="#191919")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)

    cols = ["client_id", "loan_amount", "actual_loss", "default_flag"] + [f"P{k}" for k in YEARS] + [f"x{k}" for k in YEARS]
    clients = pd.read_excel(DATA / "credit_risk_data.xlsx", sheet_name="clients", usecols=cols)
    P = clients[[f"P{k}" for k in YEARS]].to_numpy()
    x = clients[[f"x{k}" for k in YEARS]].to_numpy()

    losses, defaults = simulate(P, x, N_SIMULATIONS, SEED)
    summary = risk_metrics(losses, defaults, P, x, clients)

    pd.set_option("display.float_format", "{:,.4f}".format)
    print(summary.to_string(index=False))

    summary.round(4).to_csv(RESULTS / "mc_summary.csv", index=False)
    pd.DataFrame({"simulation": np.arange(1, N_SIMULATIONS + 1), "total_loss_mn": losses.round(4),
                  "n_defaults": defaults}).to_csv(RESULTS / "simulated_losses.csv", index=False)
    plot_distribution(losses, summary, IMAGES / "loss_distribution.png")
    print("\nSaved: results/mc_summary.csv, results/simulated_losses.csv, images/loss_distribution.png")


if __name__ == "__main__":
    main()
