# Retail Credit Risk: PD Model, Expected Loss and Monte Carlo VaR

End-to-end credit risk analysis of a retail loan portfolio of **50,000 borrowers**:
a logistic regression estimates each client's yearly probability of default, the
expected loss of the portfolio is computed with collateral recovery, a
**10,000-run Monte Carlo simulation** gives the full loss distribution (VaR, ES,
unexpected loss), and an interactive **Power BI dashboard** presents the results.

**Tools:** Python (pandas, NumPy, statsmodels, SciPy, matplotlib), Excel, Power BI (DAX, Power Query)

![Monte Carlo dashboard](images/dashboard_monte_carlo.jpg)

## Key results

| Metric | Value |
|---|---|
| Loan portfolio (sum of S) | VND 16,846 bn |
| Expected loss EL (5 years) | **VND 602.4 bn** - 3.58% of the portfolio |
| Mean 5-year PD per client | 8.11% (actual default rate 8.07%) |
| VaR 95% / VaR 99% | VND 621.2 bn / **VND 629.3 bn** |
| Expected shortfall ES 99% | VND 633.5 bn |
| Unexpected loss UL 99% = VaR 99% - EL | **VND 26.9 bn** |
| Actual loss | VND 598.7 bn - at the 37.6% quantile of the simulated distribution |
| Model discrimination (in-sample AUC) | 0.85 |

- The simulated mean (602.28 bn) matches the analytical EL (602.41 bn), which validates the simulation.
- The actual loss lies well inside the normal zone of the distribution, so the model's PDs are consistent with what happened.
- Credit score and debt-to-income are the strongest drivers: +1 SD in credit score cuts the odds of default to 0.46x, +1 SD in DTI raises them 1.82x.
- Students and borrowers with only a high-school education are the riskiest segment (average PD 15.7%).

## Problem

A bank lends to many clients. Each loan has amount **S**, a 5-year term, principal repaid at
maturity and interest paid yearly at rates d1 ... d5. The bank wants to know how much the whole
portfolio can lose, to set provisions and capital.

**Loss if a client defaults in year k.** The bank loses the principal and the interest of the
remaining years (interest of year k is assumed received). 70% of the collateral value is recovered:

```
x_k = max(0, S * (1 + d_{k+1} + ... + d_5) - 0.7 * collateral)
```

## Method

**1. Probability of default - logistic regression on panel data**
([src/logit_model.py](src/logit_model.py))

- Each client contributes one row per year until default (241,253 client-years). A client who
  defaulted is no longer at risk in later years.
- Inputs: 7 standardised quantitative variables (credit score, log income, DTI, years employed,
  LTI, log average balance, monthly transactions), dummies for age group (base: middle-aged) and
  education (base: high school), and year dummies (base: year 1; the year-5 dummy was not
  significant and was merged with year 1). All 15 coefficients are significant at p < 0.001.
- The model gives the conditional (hazard) probability h_k of default in year k given survival.
  The unconditional probability of default exactly in year k is

```
P_k = h_k * (1 - h_1) * ... * (1 - h_{k-1})        PD = P_1 + ... + P_5
```

![Odds ratios](images/odds_ratios.png)

**2. Expected loss**

```
EL_client = sum_k P_k * x_k            EL_portfolio = sum over clients of EL_client
```

**3. Monte Carlo simulation** ([src/monte_carlo.py](src/monte_carlo.py))

In each of 10,000 scenarios every client draws u ~ U(0, 1). With cumulative probabilities
C_k = P_1 + ... + P_k, the client defaults in the first year k with u < C_k (and does not default
if u >= C_5), causing loss x_k. Summing over the portfolio gives one scenario's loss; the 10,000
scenarios give the distribution, from which VaR, ES and UL are read and compared with the actual loss.

![Loss distribution](images/loss_distribution.png)

**Assumptions:** defaults are independent across clients, no macroeconomic factors, nominal
values without discounting, 5-year term for all loans, client characteristics measured once at
origination, defaults happen at year end. PDs are evaluated in-sample.

## Power BI dashboard

Four pages: Introduction, Portfolio overview, Monte Carlo simulation and Help.
The overview page filters by income band and default status, switches the segment chart between
age group, education, credit score and DTI, and shows a PD heatmap of age x education.

| Introduction | Portfolio overview |
|---|---|
| ![Introduction](images/dashboard_intro.jpg) | ![Overview](images/dashboard_overview.jpg) |
| **Monte Carlo simulation** | **Help** |
| ![Monte Carlo](images/dashboard_monte_carlo.jpg) | ![Help](images/dashboard_help.jpg) |

## Repository structure

```
data/
  credit_risk_data.xlsx    clients (50,000), Monte Carlo runs, summary, logit coefficients, segments,
                           plus a description sheet and a data dictionary (variables sheet)
  logit_panel.csv          client-year panel used to estimate the logit model
src/
  logit_model.py           estimates the model, computes P1-P5 and PD for every client, AUC, odds-ratio chart
  monte_carlo.py           10,000 simulations, EL / VaR / ES / UL, loss distribution chart
results/                   CSV outputs of the scripts
images/                    charts and dashboard screenshots
powerbi/                   Power BI project (CreditRisk.pbip) - see powerbi/HOW_TO_OPEN.md
```

Money is in VND million in the data and VND billion (bn) in the results.

## How to run

```bash
pip install -r requirements.txt
python src/logit_model.py
python src/monte_carlo.py
```

Both scripts reproduce the numbers in the Excel file and the dashboard exactly
(fixed random seed). To open the dashboard, see [powerbi/HOW_TO_OPEN.md](powerbi/HOW_TO_OPEN.md).

## Author

Nguyen Dinh Trieu
