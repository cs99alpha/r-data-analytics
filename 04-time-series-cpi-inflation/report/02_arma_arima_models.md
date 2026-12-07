US inflation: ARMA and ARIMA models
================
runner
2026-12-07

Same data as the basics script. Here the model orders (p, q) are chosen
three ways (ACF/PACF, `auto.arima`, extended ACF) and the resulting ARMA
/ ARIMA models are compared by AIC, residual diagnostics and forecast
error.

## 1. Data

``` r
train <- read.csv("data/cpius11_Train.csv", stringsAsFactors = FALSE)
test  <- read.csv("data/cpius11_Test.csv",  stringsAsFactors = FALSE)
train$date <- as.Date(as.character(train$date), format = "%m/%d/%Y")
test$date  <- as.Date(as.character(test$date),  format = "%m/%d/%Y")
tail(train, 3); head(test, 3)       # training data ends right before the test data begins
```

    ##           date     cpi  inflation
    ## 239 2010-11-01 219.240 0.01052748
    ## 240 2010-12-01 220.186 0.01394376
    ## 241 2011-01-01 221.062 0.01657332

    ##         date     cpi  inflation
    ## 1 2011-02-01 222.270 0.02163981
    ## 2 2011-03-01 223.490 0.02701610
    ## 3 2011-04-01 224.433 0.03128317

``` r
rate_train    <- train$inflation
rate_test     <- test$inflation
rate_train_ts <- zoo(rate_train, train$date)
rate_test_ts  <- zoo(rate_test,  test$date)
```

``` r
par(mfrow = c(2, 2))
hist(rate_train, prob = TRUE, xlab = "rate", main = "Histogram")
lines(density(rate_train), col = "blue", lwd = 2)
qqnorm(rate_train); qqline(rate_train, col = 2)
plot(rate_train_ts, xlab = "year", ylab = "rate", main = "Training series")
acf(coredata(rate_train_ts), lag.max = 20, main = "ACF")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/02_arma_arima_models_files/figure-gfm/explore-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

## 2. Stationarity

The ACF decays slowly, so difference once. The differenced series is
stationary (ADF test below, H0 = non-stationary) but still serially
correlated (Ljung-Box).

``` r
rate_diff <- diff(rate_train_ts)
adf.test(coredata(rate_diff))
```

    ## 
    ##  Augmented Dickey-Fuller Test
    ## 
    ## data:  coredata(rate_diff)
    ## Dickey-Fuller = -6.0736, Lag order = 6, p-value = 0.01
    ## alternative hypothesis: stationary

``` r
c(lag6  = Box.test(coredata(rate_diff), lag = 6,  type = "Ljung")$p.value,
  lag12 = Box.test(coredata(rate_diff), lag = 12, type = "Ljung")$p.value)
```

    ##       lag6      lag12 
    ## 4.2467e-07 0.0000e+00

``` r
par(mfrow = c(1, 3))
plot(rate_diff, xlab = "year", ylab = "change", main = "First difference")
acf(coredata(rate_diff),  lag.max = 20, main = "ACF")
pacf(coredata(rate_diff), lag.max = 20, main = "PACF")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/02_arma_arima_models_files/figure-gfm/diff-plots-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

## 3. Choosing (p, q) three ways

**(a) ACF/PACF:** p = 2, q = 1.

**(b) `auto.arima`:**

``` r
d_train <- coredata(rate_diff)
auto.arima(d_train, max.P = 15, max.Q = 15, ic = "aic")
```

    ## Series: d_train 
    ## ARIMA(1,0,3) with non-zero mean 
    ## 
    ## Coefficients:
    ##           ar1     ma1     ma2      ma3    mean
    ##       -0.7125  1.3277  0.3392  -0.3468  -2e-04
    ## s.e.   0.0621  0.0756  0.1109   0.0642   3e-04
    ## 
    ## sigma^2 = 1.331e-05:  log likelihood = 1007.31
    ## AIC=-2002.62   AICc=-2002.26   BIC=-1981.74

**(c) Extended ACF:** suggests p = 1, q = 3.

``` r
eacf(d_train)
```

    ## AR/MA
    ##   0 1 2 3 4 5 6 7 8 9 10 11 12 13
    ## 0 x o o o o o o o o o o  x  x  o 
    ## 1 x x o o o o o o o o o  x  x  o 
    ## 2 x o x o x o o o o o o  x  o  o 
    ## 3 x o x o o o o o o o o  x  x  o 
    ## 4 o x x o o o o o o o o  x  x  x 
    ## 5 x o x x o o o o o o o  x  x  x 
    ## 6 x o x o o o o o o o o  x  x  x 
    ## 7 x x o o o o o o o o o  x  x  x

No seasonality is visible in the series or in the `auto.arima` result,
so no SARIMA model.

## 4. Candidate models

``` r
fit_ml <- function(x, o) arima(x, order = o, method = "ML")
specs_diff <- list(AR1 = c(1,0,0), AR2 = c(2,0,0), MA1 = c(0,0,1), MA2 = c(0,0,2),
                   MA3 = c(0,0,3), ARMA12 = c(1,0,2), ARMA13 = c(1,0,3), ARMA21 = c(2,0,1))
specs_int  <- list(ARIMA112 = c(1,1,2), ARIMA113 = c(1,1,3), ARIMA211 = c(2,1,1))
r_train <- coredata(rate_train_ts)

fits  <- c(lapply(specs_diff, function(o) fit_ml(d_train, o)),
           lapply(specs_int,  function(o) fit_ml(r_train, o)))
specs <- c(specs_diff, specs_int)
```

### AIC and residual diagnostics

Lower AIC is better (remember the values are negative, so **more
negative is better**). A good model also leaves white-noise residuals:
Ljung-Box p-value *above* 0.05. Jarque-Bera tests residual normality (p
*below* 0.05 means not normal).

``` r
diag_row <- function(fit, o) {
  r <- na.omit(fit$residuals); k <- o[1] + o[3]
  c(AIC = AIC(fit),
    LjungBox_lag6  = Box.test(r, lag = 6,  type = "Ljung", fitdf = min(k, 5))$p.value,
    LjungBox_lag12 = Box.test(r, lag = 12, type = "Ljung", fitdf = k)$p.value,
    JarqueBera     = jarque.bera.test(r)$p.value)
}
diag_table <- t(sapply(names(fits), function(m) diag_row(fits[[m]], specs[[m]])))
round(diag_table[order(diag_table[, "AIC"]), ], 4)
```

    ##                AIC LjungBox_lag6 LjungBox_lag12 JarqueBera
    ## ARIMA113 -2004.359        0.0161              0          0
    ## ARMA13   -2002.623        0.0163              0          0
    ## ARIMA112 -1985.682        0.2196              0          0
    ## MA3      -1983.940        0.3727              0          0
    ## ARMA12   -1983.926        0.2044              0          0
    ## AR2      -1981.500        0.1165              0          0
    ## ARIMA211 -1981.479        0.0657              0          0
    ## MA1      -1980.465        0.1099              0          0
    ## ARMA21   -1979.722        0.0674              0          0
    ## MA2      -1979.144        0.0633              0          0
    ## AR1      -1970.240        0.0028              0          0

``` r
aic <- sort(diag_table[, "AIC"])
par(mar = c(4, 7, 3, 1))
barplot(aic - max(aic), horiz = TRUE, las = 1, col = "steelblue",
        main = "AIC relative to the worst model (more negative = better)", xlab = "AIC difference")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/02_arma_arima_models_files/figure-gfm/aic-plot-1.png)<!-- -->

``` r
par(mar = c(5, 4, 4, 2) + 0.1)
```

## 5. Forecasting the ten held-out months

Models on the differenced series forecast monthly *changes*, so they are
scored against the actual changes (first one measured from the last
training month). ARIMA models forecast the rate itself and are scored
against the actual rates.

``` r
h <- length(rate_test)
test_change <- diff(c(tail(rate_train, 1), rate_test))
score <- function(truth, pred) c(MAE = mean(abs(truth - pred)), RMSE = sqrt(mean((truth - pred)^2)))

errs <- t(sapply(names(fits), function(m) {
  pr <- predict(fits[[m]], n.ahead = h)$pred          # $pred only (not the standard errors)
  if (m %in% names(specs_diff)) score(test_change, pr) else score(rate_test, pr)
}))
errs <- cbind(errs, AIC = diag_table[, "AIC"])
round(errs[order(errs[, "MAE"]), ], 5)
```

    ##              MAE    RMSE       AIC
    ## AR1      0.00267 0.00307 -1970.240
    ## MA2      0.00277 0.00322 -1979.144
    ## MA1      0.00279 0.00325 -1980.465
    ## ARMA21   0.00285 0.00336 -1979.722
    ## AR2      0.00286 0.00337 -1981.500
    ## MA3      0.00289 0.00342 -1983.940
    ## ARMA12   0.00289 0.00337 -1983.926
    ## ARMA13   0.00324 0.00388 -2002.623
    ## ARIMA112 0.01659 0.01733 -1985.682
    ## ARIMA211 0.01660 0.01737 -1981.479
    ## ARIMA113 0.01814 0.01885 -2004.359

Naive benchmarks (a model should beat these):

``` r
rbind(`no change in the change` = score(test_change, rep(0, h)),
      `rate stays at last value` = score(rate_test, rep(tail(rate_train, 1), h)))
```

    ##                                  MAE       RMSE
    ## no change in the change  0.002766491 0.00323078
    ## rate stays at last value 0.016515953 0.01724268

``` r
best_int <- names(specs_int)[which.min(errs[names(specs_int), "MAE"])]
fc <- predict(fits[[best_int]], n.ahead = h)
plot(test$date, rate_test, type = "b", pch = 16, col = "grey40", xlab = "month", ylab = "inflation rate",
     main = paste("Held-out months: actual vs", best_int), ylim = range(rate_test, fc$pred))
lines(test$date, fc$pred, type = "b", col = "red", lwd = 2)
legend("topleft", c("actual", "forecast"), col = c("grey40", "red"), pch = c(16, 1), lty = 1, bty = "n")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/02_arma_arima_models_files/figure-gfm/forecast-plot-1.png)<!-- -->

## 6. Summary

AIC and hold-out error need not agree, and with only ten test points the
hold-out ranking is noisy. The tables above show both so the trade-off
is visible.
