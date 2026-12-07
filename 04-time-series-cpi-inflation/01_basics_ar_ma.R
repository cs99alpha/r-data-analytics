#' ---
#' title: "US inflation: time-series basics (AR and MA models)"
#' output: github_document
#' ---
#'
#' Monthly US inflation (year-over-year change in CPI-U), January 1991 to January 2011
#' for training and the next ten months (Feb-Nov 2011) held out for testing.
#' This part covers the basics: distribution, stationarity, differencing, and a first
#' comparison of AR and MA models.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)
library(zoo)
library(tseries)
library(forecast)

#' ## 1. Load the data
train <- read.csv("data/cpius11_Train.csv")
test  <- read.csv("data/cpius11_Test.csv")
rate      <- train$inflation
rate_test <- test$inflation
ratets    <- zoo(rate, as.Date(as.character(train$date), format = "%m/%d/%Y"))
c(train_months = length(rate), test_months = length(rate_test))

#' ## 2. Distribution
#+ distribution
par(mfrow = c(1, 2))
hist(rate, prob = TRUE, xlab = "inflation rate", main = "Histogram")
lines(density(rate), col = "blue", lwd = 2)
qqnorm(rate); qqline(rate, col = 2)
par(mfrow = c(1, 1))

#' The distribution is slightly left-skewed, and the Q-Q plot is close to a line apart
#' from a tail. A Jarque-Bera test formally tests normality (H0: normal; a small p-value
#' *rejects* normality):
jarque.bera.test(coredata(ratets))

#' ## 3. Trend and serial correlation
#+ timeplot
plot(ratets, xlab = "year", ylab = "inflation rate", main = "US inflation, 1991-2011")

#+ acf-raw
acf(coredata(ratets), lag.max = 15, main = "ACF of the inflation rate")
Box.test(coredata(ratets), lag = 15, type = "Ljung")

#' Strong, slowly decaying autocorrelation: the rate is serially correlated.
#'
#' ## 4. Stationarity and differencing
#'
#' The Augmented Dickey-Fuller test has H0 "unit root (non-stationary)"; a small p-value
#' supports stationarity.
adf.test(coredata(ratets))
ratets2 <- diff(ratets)
adf.test(coredata(ratets2))

#+ differenced
plot(ratets2, xlab = "year", ylab = "monthly change in rate", main = "First difference")

#' ## 5. AR models
#+ pacf
pacf(coredata(ratets2), lag.max = 15, main = "PACF of the differenced series")

#' The PACF cuts off around lag 5, suggesting AR(5). `ar()` with maximum likelihood
#' instead picks the order by AIC:
m1 <- ar(coredata(ratets2), method = "mle")
m1$order
m2 <- arima(coredata(ratets2), order = c(5, 0, 0))
m2

#' ## 6. MA models
#+ acf-diff
acf(coredata(ratets2), lag.max = 15, main = "ACF of the differenced series")

#' The ACF cuts off after lag 1, suggesting MA(1):
m4 <- arima(coredata(ratets2), order = c(0, 0, 1))
m4

#' ## 7. Comparison
#'
#' By AIC (lower is better):
c(`AR(5)` = AIC(m2), `MA(1)` = AIC(m4))

#' By forecast error on the ten held-out months. The models describe the *change*
#' in the rate, so they are scored against the actual changes (the first one measured
#' from the last training month):
h <- length(rate_test)
test_change <- diff(c(tail(rate, 1), rate_test))
score <- function(pred) c(MAE = mean(abs(test_change - pred)),
                          RMSE = sqrt(mean((test_change - pred)^2)))
rbind(`AR (mle, auto order)` = score(predict(m1, n.ahead = h)$pred),
      `AR(5)`                = score(predict(m2, n.ahead = h)$pred),
      `MA(1)`                = score(predict(m4, n.ahead = h)$pred),
      `zero change`          = score(rep(0, h)))

#' The last row is a naive "no change" benchmark: a model is only useful if it beats it.
