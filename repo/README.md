# Data analytics in R

Six statistical-modelling projects in R covering regression, classification and time series on public data sets.
Every script is a self-contained, reproducible analysis, and a GitHub Actions workflow re-runs all of them and
publishes the rendered reports (code, output and plots) into each project's `report/` folder.

| Project | Methods | Data |
|---|---|---|
| [01 - Auto MPG](01-linear-regression-autompg) | multiple linear regression, selection by p-value and AIC, residual diagnostics, cross-validation | UCI Auto MPG |
| [02 - Adult income](02-classification-adult-income) | kNN, Naive Bayes, logistic regression, compared by cross-validated accuracy | UCI Adult |
| [03 - Tag counts](03-time-series-tag-counts) | ARIMA family, ACF/PACF/EACF/`auto.arima`, hold-out and rolling-origin evaluation | daily tag counts |
| [04 - CPI inflation](04-time-series-cpi-inflation) | AR/MA/ARMA/ARIMA by AIC and forecast error, naive benchmarks | US CPI-U |
| [05 - Regression and ANOVA](05-regression-and-anova) | multiple and polynomial regression, log transforms, Cook's distance, one-way ANOVA | small data sets |
| [06 - Bank marketing](06-bank-marketing-logistic) | logistic regression on imbalanced data, leakage-free evaluation, ROC/AUC | UCI Bank Marketing |

## Running it

Locally:

```r
source("install_packages.R")                 # once
rmarkdown::render("01-linear-regression-autompg/analysis.R")
```

Scripts expect to be rendered or sourced from their own folder because data paths are relative.
On GitHub: **Actions -> Run analyses -> Run workflow** renders every project and commits the reports.

## Methodological notes

A few choices that matter more than the model details:

- **No label leakage.** Features never contain the target (guarded with `stopifnot()` where it was an easy mistake to make).
- **Split before resampling.** In the bank project the data is split first and only the training portion is balanced.
- **Honest time-series scoring.** Forecasts are aligned with the right test observations, use only the point forecast
  (not the standard errors), and are compared with naive benchmarks.
- **Diagnostics read correctly.** Ljung-Box p > 0.05 is good for residuals; Jarque-Bera p < 0.05 means non-normal.

## License

Code: MIT (see `LICENSE`). Data sets keep their original terms: the UCI data sets are CC BY 4.0, the CPI series is public BLS data.
