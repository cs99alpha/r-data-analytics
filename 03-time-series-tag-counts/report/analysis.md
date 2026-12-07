Forecasting daily tag counts with ARIMA models
================
runner
2026-12-07

Daily count of a social-media tag over about six years (2,251
observations from 2004-09-01). The goal is to find an ARIMA-family model
that forecasts the last 20% of the series well, choosing the model
orders in three independent ways and evaluating with both a hold-out
split and rolling-origin cross-validation.

## 1. Data and 80/20 split (in time order)

``` r
myd <- read.csv("data/TagBush.csv", stringsAsFactors = FALSE)
myd$Date <- as.Date(as.character(myd$Date), format = "%m/%d/%Y")

n       <- nrow(myd)
n_train <- floor(0.8 * n)
train   <- myd[1:n_train, ]
test    <- myd[(n_train + 1):n, ]
c(train = nrow(train), test = nrow(test))
```

    ## train  test 
    ##  1800   451

``` r
tagcounts       <- myd$tagcounts
train_ts        <- zoo(train$tagcounts, train$Date)
test_ts         <- zoo(test$tagcounts,  test$Date)
```

## 2. Look at the training data

``` r
par(mfrow = c(2, 2))
hist(train$tagcounts, prob = TRUE, xlab = "tag count", main = "Histogram")
xfit <- seq(min(train$tagcounts), max(train$tagcounts), length = 40)
lines(xfit, dnorm(xfit, mean(train$tagcounts), sd(train$tagcounts)), col = "blue", lwd = 2)
qqnorm(train$tagcounts); qqline(train$tagcounts, col = 2)
plot(train_ts, xlab = "time", ylab = "tag count", main = "Daily tag count")
acf(coredata(train_ts), lag.max = 20, main = "ACF of the raw series")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/03-time-series-tag-counts/report/analysis_files/figure-gfm/explore-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The ACF decays slowly, so the series is not stationary. First
differencing fixes that:

``` r
train_diff <- diff(train_ts)
```

``` r
par(mfrow = c(1, 2))
plot(train_diff, xlab = "time", ylab = "change", main = "First difference")
acf(coredata(train_diff), lag.max = 20, main = "ACF of the differenced series")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/03-time-series-tag-counts/report/analysis_files/figure-gfm/differenced-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

Ljung-Box test on the differenced series (H0: no serial correlation).
Small p-values mean there is structure left to model:

``` r
c(lag6  = Box.test(train_diff, lag = 6,  type = "Ljung")$p.value,
  lag12 = Box.test(train_diff, lag = 12, type = "Ljung")$p.value)
```

    ##  lag6 lag12 
    ##     0     0

## 3. Choosing the orders (p, q) three ways

**(a) PACF / ACF.** The PACF suggests p = 6 or 9; the ACF suggests q =
1.

``` r
pacf(coredata(train_diff), lag.max = 20, main = "PACF of the differenced series")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/03-time-series-tag-counts/report/analysis_files/figure-gfm/pacf-1.png)<!-- -->

**(b) Extended ACF.** The corner of “o” marks suggests low orders (p =
1, q = 2 or 3).

``` r
eacf(coredata(train_diff))
```

    ## AR/MA
    ##   0 1 2 3 4 5 6 7 8 9 10 11 12 13
    ## 0 x o o o o o x x o o o  o  o  o 
    ## 1 x x o o o o x x o o o  o  o  o 
    ## 2 x x o o o o o o o o o  o  o  o 
    ## 3 x x x o o o o o o o o  o  o  o 
    ## 4 x x x x x o o o o o o  o  o  o 
    ## 5 x x x x x x o o o o o  o  o  o 
    ## 6 x x x x x x o x o o o  o  o  o 
    ## 7 x x x o x x x x o o o  o  o  o

**(c) `auto.arima`** (AIC criterion):

``` r
auto.arima(coredata(train_diff), max.P = 15, max.Q = 15, ic = "aic")
```

    ## Series: coredata(train_diff) 
    ## ARIMA(1,0,3) with zero mean 
    ## 
    ## Coefficients:
    ##          ar1      ma1     ma2     ma3
    ##       0.9166  -1.7202  0.6777  0.0452
    ## s.e.  0.0198   0.0302  0.0459  0.0247
    ## 
    ## sigma^2 = 25.22:  log likelihood = -5455.01
    ## AIC=10920.02   AICc=10920.05   BIC=10947.49

No seasonal effect is visible, so no SARIMA model is fitted.

## 4. Candidate models

ARMA models are fitted on the **differenced** series; ARIMA(p,1,q)
models on the raw series.

``` r
fit_ml <- function(x, o) arima(x, order = o, method = "ML")
d_train <- coredata(train_diff)
r_train <- coredata(train_ts)

specs_diff <- list(AR1 = c(1,0,0), AR5 = c(5,0,0), AR6 = c(6,0,0), AR9 = c(9,0,0),
                   MA1 = c(0,0,1), MA2 = c(0,0,2),
                   ARMA12 = c(1,0,2), ARMA61 = c(6,0,1), ARMA91 = c(9,0,1))
specs_int  <- list(ARIMA112 = c(1,1,2), ARIMA611 = c(6,1,1), ARIMA911 = c(9,1,1))

fits <- c(lapply(specs_diff, function(o) fit_ml(d_train, o)),
          lapply(specs_int,  function(o) fit_ml(r_train, o)))
```

### Residual diagnostics

A good model leaves residuals that look like white noise: a **Ljung-Box
p-value above 0.05** (no leftover autocorrelation; degrees of freedom
adjusted for the fitted parameters). Jarque-Bera tests normality: p
below 0.05 means the residuals are *not* normal.

``` r
diag_row <- function(fit, o) {
  r <- na.omit(fit$residuals); k <- o[1] + o[3]
  c(AIC = AIC(fit),
    LjungBox_lag6  = Box.test(r, lag = 6,  type = "Ljung", fitdf = min(k, 5))$p.value,
    LjungBox_lag12 = Box.test(r, lag = 12, type = "Ljung", fitdf = k)$p.value,
    JarqueBera     = jarque.bera.test(r)$p.value)
}
specs <- c(specs_diff, specs_int)
diag_table <- t(sapply(names(fits), function(m) diag_row(fits[[m]], specs[[m]])))
round(diag_table, 4)
```

    ##               AIC LjungBox_lag6 LjungBox_lag12 JarqueBera
    ## AR1      11402.10        0.0000         0.0000          0
    ## AR5      11040.46        0.0000         0.0000          0
    ## AR6      11005.84        0.0001         0.0000          0
    ## AR9      10987.54        0.0755         0.0000          0
    ## MA1      10958.77        0.0136         0.0010          0
    ## MA2      10941.69        0.3616         0.0689          0
    ## ARMA12   10925.29        0.0428         0.0577          0
    ## ARMA61   10929.73        0.3947         0.0555          0
    ## ARMA91   10925.36        0.8777         0.4462          0
    ## ARIMA112 10923.41        0.0430         0.0574          0
    ## ARIMA611 10927.81        0.3973         0.0558          0
    ## ARIMA911 10923.47        0.8740         0.4442          0

## 5. Hold-out evaluation

Every model forecasts the whole test period. Models fitted to the
differenced series are scored against the differenced test series
(day-to-day changes, with the first change measured from the last
training day); the ARIMA models are scored against the raw test counts.

``` r
regr_eval <- function(trues, preds) {
  e <- trues - preds
  c(MAE = mean(abs(e)), RMSE = sqrt(mean(e^2)))
}
h <- nrow(test)
test_diff <- diff(c(tail(r_train, 1), test$tagcounts))

errs <- t(sapply(names(fits), function(m) {
  pr <- predict(fits[[m]], n.ahead = h)$pred          # $pred only (not the standard errors)
  if (m %in% names(specs_diff)) regr_eval(test_diff, pr) else regr_eval(test$tagcounts, pr)
}))
errs <- cbind(errs, AIC = diag_table[, "AIC"])
round(errs[order(errs[, "MAE"]), ], 4)
```

    ##             MAE   RMSE      AIC
    ## AR6      2.8304 5.7902 11005.84
    ## AR9      2.8307 5.7906 10987.54
    ## ARMA91   2.8314 5.7908 10925.36
    ## MA1      2.8323 5.7915 10958.77
    ## MA2      2.8325 5.7915 10941.69
    ## ARMA12   2.8332 5.7915 10925.29
    ## ARMA61   2.8347 5.7919 10929.73
    ## AR1      2.8361 5.7922 11402.10
    ## AR5      2.8364 5.7925 11040.46
    ## ARIMA112 2.9109 4.7329 10923.41
    ## ARIMA911 2.9174 4.7352 10923.47
    ## ARIMA611 2.9298 4.7404 10927.81

The MAE of the differenced-series models and of the ARIMA models are on
different scales (changes vs. levels), so compare within each group.

``` r
par(mfrow = c(1, 2), mar = c(6, 4, 3, 1))
g1 <- errs[names(specs_diff), "MAE"]; g2 <- errs[names(specs_int), "MAE"]
barplot(g1, las = 2, col = "steelblue", main = "Hold-out MAE: differenced models", ylab = "MAE")
barplot(g2, las = 2, col = "darkorange", main = "Hold-out MAE: ARIMA (levels)", ylab = "MAE")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/03-time-series-tag-counts/report/analysis_files/figure-gfm/holdout-plot-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

Forecast of the best ARIMA model against what actually happened:

``` r
best_int <- names(g2)[which.min(g2)]
fc <- predict(fits[[best_int]], n.ahead = h)
```

``` r
plot(test$Date, test$tagcounts, type = "l", col = "grey50", xlab = "date", ylab = "tag count",
     main = paste("Test period: actual vs", best_int, "forecast"))
lines(test$Date, fc$pred, col = "red", lwd = 2)
legend("topright", c("actual", "forecast"), col = c("grey50", "red"), lty = 1, bty = "n")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/03-time-series-tag-counts/report/analysis_files/figure-gfm/forecast-plot-1.png)<!-- -->

## 6. Rolling-origin evaluation (cross-validation for time series)

Instead of one split, the models forecast 3 days ahead from each of 8
consecutive origins at the end of the (differenced) series. This gives a
more stable ranking.

``` r
x <- as.numeric(diff(tagcounts))
ourModels <- list(c(6,0,0), c(9,0,0), c(0,0,1), c(6,0,1), c(9,0,1), c(3,0,0), c(3,0,1), c(3,0,3))
ourNames  <- c("AR6", "AR9", "MA1", "ARMA61", "ARMA91", "AR3", "ARMA31", "ARMA33")
ourCall   <- "predict(arima(data, order=ourModels[[i]]), n.ahead=h)"
ourValue  <- c("pred")

ourForecasts <- array(NA, c(8, 3, 8))       # model x horizon x origin
for (i in 1:8) {
  ourROReturn <- ro(data = x, h = 3, origins = 8, call = ourCall, value = ourValue, co = TRUE)
  ourForecasts[i, , ] <- ourROReturn$pred
}
ourHoldout <- ourROReturn$holdout            # horizon x origin

ro_mae <- setNames(sapply(1:8, function(i) mean(abs(ourHoldout - ourForecasts[i, , ]))), ourNames)
round(sort(ro_mae), 4)
```

    ## ARMA61    MA1 ARMA31 ARMA33    AR3 ARMA91    AR9    AR6 
    ## 4.9143 4.9190 4.9249 4.9599 5.0615 5.1909 5.1947 5.2884

``` r
barplot(sort(ro_mae), las = 2, col = "steelblue", main = "Rolling-origin MAE (3 steps ahead, 8 origins)",
        ylab = "MAE")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/03-time-series-tag-counts/report/analysis_files/figure-gfm/ro-plot-1.png)<!-- -->
