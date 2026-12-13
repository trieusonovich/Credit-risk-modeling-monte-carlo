# Opening the Power BI report

1. Clone or download the whole repository (keep the folder structure).
2. Open `powerbi/CreditRisk.pbip` in Power BI Desktop (Developer mode / PBIP support enabled).
3. Home > Transform data > Edit parameters > set **FilePath** to the full path of
   `data/credit_risk_data.xlsx` on your machine, then click **Apply changes** / **Refresh**.
   (Power BI does not support relative file paths, so this one-time step is needed.)

Report pages: Introduction, Overview, Monte Carlo, Help.
Tables: Clients, Clients_by_Year, Monte_Carlo, MC_Summary, Logit_Coefficients, Segments and `_Measures` (all DAX measures).
