# Time series - daily tag counts

Forecast the daily count of a social-media tag (2,251 days from 2004-09-01) with AR / MA / ARMA / ARIMA models.

**Code:** [`analysis.R`](analysis.R) &nbsp;|&nbsp; **Report with plots:** [`report/analysis.md`](report/analysis.md) &nbsp;|&nbsp; **Data:** `data/TagBush.csv`

## Approach

1. 80/20 split in time order.
2. Slowly decaying ACF -> **first differencing**; Ljung-Box shows structure remains.
3. Model orders chosen **three ways**: ACF/PACF, extended ACF, `auto.arima`. No seasonality, so no SARIMA.
4. Residual diagnostics: Ljung-Box (degrees of freedom adjusted for fitted parameters) and Jarque-Bera.
5. **Hold-out evaluation** and **rolling-origin evaluation** (8 origins, 3 steps ahead).

## Reading the diagnostics

A Ljung-Box p-value **above** 0.05 means no evidence of leftover autocorrelation (what you want);
a Jarque-Bera p-value **below** 0.05 means the residuals are not normal.
