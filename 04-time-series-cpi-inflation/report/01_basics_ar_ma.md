US inflation: time-series basics (AR and MA models)
================
runner
2026-12-07

Monthly US inflation (year-over-year change in CPI-U), January 1991 to
January 2011 for training and the next ten months (Feb-Nov 2011) held
out for testing. This part covers the basics: distribution,
stationarity, differencing, and a first comparison of AR and MA models.

## 1. Load the data

``` r
train <- read.csv("data/cpius11_Train.csv")
test  <- read.csv("data/cpius11_Test.csv")
rate      <- train$inflation
rate_test <- test$inflation
ratets    <- zoo(rate, as.Date(as.character(train$date), format = "%m/%d/%Y"))
c(train_months = length(rate), test_months = length(rate_test))
```

    ## train_months  test_months 
    ##          241           10

## 2. Distribution

``` r
par(mfrow = c(1, 2))
hist(rate, prob = TRUE, xlab = "inflation rate", main = "Histogram")
lines(density(rate), col = "blue", lwd = 2)
qqnorm(rate); qqline(rate, col = 2)
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/01_basics_ar_ma_files/figure-gfm/distribution-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The distribution is slightly left-skewed, and the Q-Q plot is close to a
line apart from a tail. A Jarque-Bera test formally tests normality (H0:
normal; a small p-value *rejects* normality):

``` r
jarque.bera.test(coredata(ratets))
```

    ## 
    ##  Jarque Bera Test
    ## 
    ## data:  coredata(ratets)
    ## X-squared = 77.926, df = 2, p-value < 2.2e-16

## 3. Trend and serial correlation

``` r
plot(ratets, xlab = "year", ylab = "inflation rate", main = "US inflation, 1991-2011")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/01_basics_ar_ma_files/figure-gfm/timeplot-1.png)<!-- -->

``` r
acf(coredata(ratets), lag.max = 15, main = "ACF of the inflation rate")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/01_basics_ar_ma_files/figure-gfm/acf-raw-1.png)<!-- -->

``` r
Box.test(coredata(ratets), lag = 15, type = "Ljung")
```

    ## 
    ##  Box-Ljung test
    ## 
    ## data:  coredata(ratets)
    ## X-squared = 668.22, df = 15, p-value < 2.2e-16

Strong, slowly decaying autocorrelation: the rate is serially
correlated.

## 4. Stationarity and differencing

The Augmented Dickey-Fuller test has H0 “unit root (non-stationary)”; a
small p-value supports stationarity.

``` r
adf.test(coredata(ratets))
```

    ## 
    ##  Augmented Dickey-Fuller Test
    ## 
    ## data:  coredata(ratets)
    ## Dickey-Fuller = -4.413, Lag order = 6, p-value = 0.01
    ## alternative hypothesis: stationary

``` r
ratets2 <- diff(ratets)
adf.test(coredata(ratets2))
```

    ## 
    ##  Augmented Dickey-Fuller Test
    ## 
    ## data:  coredata(ratets2)
    ## Dickey-Fuller = -6.0736, Lag order = 6, p-value = 0.01
    ## alternative hypothesis: stationary

``` r
plot(ratets2, xlab = "year", ylab = "monthly change in rate", main = "First difference")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/01_basics_ar_ma_files/figure-gfm/differenced-1.png)<!-- -->

## 5. AR models

``` r
pacf(coredata(ratets2), lag.max = 15, main = "PACF of the differenced series")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/01_basics_ar_ma_files/figure-gfm/pacf-1.png)<!-- -->

The PACF cuts off around lag 5, suggesting AR(5). `ar()` with maximum
likelihood instead picks the order by AIC:

``` r
m1 <- ar(coredata(ratets2), method = "mle")
m1$order
```

    ## [1] 12

``` r
m2 <- arima(coredata(ratets2), order = c(5, 0, 0))
m2
```

    ## 
    ## Call:
    ## arima(x = coredata(ratets2), order = c(5, 0, 0))
    ## 
    ## Coefficients:
    ##          ar1      ar2      ar3     ar4      ar5  intercept
    ##       0.4744  -0.2416  -0.0045  0.0731  -0.1408     -2e-04
    ## s.e.  0.0638   0.0706   0.0723  0.0705   0.0636      3e-04
    ## 
    ## sigma^2 estimated as 1.437e-05:  log likelihood = 997.31,  aic = -1980.62

## 6. MA models

``` r
acf(coredata(ratets2), lag.max = 15, main = "ACF of the differenced series")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/04-time-series-cpi-inflation/report/01_basics_ar_ma_files/figure-gfm/acf-diff-1.png)<!-- -->

The ACF cuts off after lag 1, suggesting MA(1):

``` r
m4 <- arima(coredata(ratets2), order = c(0, 0, 1))
m4
```

    ## 
    ## Call:
    ## arima(x = coredata(ratets2), order = c(0, 0, 1))
    ## 
    ## Coefficients:
    ##          ma1  intercept
    ##       0.4452     -2e-04
    ## s.e.  0.0516      4e-04
    ## 
    ## sigma^2 estimated as 1.488e-05:  log likelihood = 993.23,  aic = -1980.46

## 7. Comparison

By AIC (lower is better):

``` r
c(`AR(5)` = AIC(m2), `MA(1)` = AIC(m4))
```

    ##     AR(5)     MA(1) 
    ## -1980.619 -1980.465

By forecast error on the ten held-out months. The models describe the
*change* in the rate, so they are scored against the actual changes (the
first one measured from the last training month):

``` r
h <- length(rate_test)
test_change <- diff(c(tail(rate, 1), rate_test))
score <- function(pred) c(MAE = mean(abs(test_change - pred)),
                          RMSE = sqrt(mean((test_change - pred)^2)))
rbind(`AR (mle, auto order)` = score(predict(m1, n.ahead = h)$pred),
      `AR(5)`                = score(predict(m2, n.ahead = h)$pred),
      `MA(1)`                = score(predict(m4, n.ahead = h)$pred),
      `zero change`          = score(rep(0, h)))
```

    ##                              MAE        RMSE
    ## AR (mle, auto order) 0.003157013 0.003579948
    ## AR(5)                0.002920593 0.003375229
    ## MA(1)                0.002791886 0.003252786
    ## zero change          0.002766491 0.003230780

The last row is a naive “no change” benchmark: a model is only useful if
it beats it.
