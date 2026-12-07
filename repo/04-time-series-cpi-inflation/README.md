# Time series - US inflation (CPI-U)

Monthly US inflation (year-over-year change in CPI-U), 1991-2011; the last ten months are held out.

| Script | Report | Contents |
|---|---|---|
| [`01_basics_ar_ma.R`](01_basics_ar_ma.R) | [`report/01_basics_ar_ma.md`](report/01_basics_ar_ma.md) | distribution, ADF test, differencing, ACF/PACF; AR vs MA models, scored against a "no change" benchmark |
| [`02_arma_arima_models.R`](02_arma_arima_models.R) | [`report/02_arma_arima_models.md`](report/02_arma_arima_models.md) | ARMA/ARIMA with orders from ACF/PACF, `auto.arima` and EACF; AIC, residual diagnostics and forecast error |

**Data:** `data/cpius11_Train.csv`, `data/cpius11_Test.csv` (public BLS data)

## Notes

- AIC values here are negative: **the most negative is best**. AIC and hold-out error can disagree, and
  ten test points make the hold-out ranking noisy; both are shown.
- Models on the differenced series forecast *changes* and are scored against actual changes;
  ARIMA models forecast levels and are scored against actual levels.
