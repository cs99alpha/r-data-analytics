#' ---
#' title: "US inflation: ARMA and ARIMA models"
#' output: github_document
#' ---
#'
#' Same data as the basics script. Here the model orders (p, q) are chosen three ways
#' (ACF/PACF, `auto.arima`, extended ACF) and the resulting ARMA / ARIMA models are
#' compared by AIC, residual diagnostics and forecast error.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)
library(zoo)
library(tseries)
library(forecast)
library(TSA)

#' ## 1. Data
train <- read.csv("data/cpius11_Train.csv", stringsAsFactors = FALSE)
test  <- read.csv("data/cpius11_Test.csv",  stringsAsFactors = FALSE)
train$date <- as.Date(as.character(train$date), format = "%m/%d/%Y")
test$date  <- as.Date(as.character(test$date),  format = "%m/%d/%Y")
tail(train, 3); head(test, 3)       # training data ends right before the test data begins

rate_train    <- train$inflation
rate_test     <- test$inflation
rate_train_ts <- zoo(rate_train, train$date)
rate_test_ts  <- zoo(rate_test,  test$date)

#+ explore
par(mfrow = c(2, 2))
hist(rate_train, prob = TRUE, xlab = "rate", main = "Histogram")
lines(density(rate_train), col = "blue", lwd = 2)
qqnorm(rate_train); qqline(rate_train, col = 2)
plot(rate_train_ts, xlab = "year", ylab = "rate", main = "Training series")
acf(coredata(rate_train_ts), lag.max = 20, main = "ACF")
par(mfrow = c(1, 1))

#' ## 2. Stationarity
#'
#' The ACF decays slowly, so difference once. The differenced series is stationary
#' (ADF test below, H0 = non-stationary) but still serially correlated (Ljung-Box).
rate_diff <- diff(rate_train_ts)
adf.test(coredata(rate_diff))
c(lag6  = Box.test(coredata(rate_diff), lag = 6,  type = "Ljung")$p.value,
  lag12 = Box.test(coredata(rate_diff), lag = 12, type = "Ljung")$p.value)

#+ diff-plots
par(mfrow = c(1, 3))
plot(rate_diff, xlab = "year", ylab = "change", main = "First difference")
acf(coredata(rate_diff),  lag.max = 20, main = "ACF")
pacf(coredata(rate_diff), lag.max = 20, main = "PACF")
par(mfrow = c(1, 1))

#' ## 3. Choosing (p, q) three ways
#'
#' **(a) ACF/PACF:** p = 2, q = 1.
#'
#' **(b) `auto.arima`:**
d_train <- coredata(rate_diff)
auto.arima(d_train, max.P = 15, max.Q = 15, ic = "aic")

#' **(c) Extended ACF:** suggests p = 1, q = 3.
eacf(d_train)

#' No seasonality is visible in the series or in the `auto.arima` result, so no SARIMA model.
#'
#' ## 4. Candidate models
fit_ml <- function(x, o) arima(x, order = o, method = "ML")
specs_diff <- list(AR1 = c(1,0,0), AR2 = c(2,0,0), MA1 = c(0,0,1), MA2 = c(0,0,2),
                   MA3 = c(0,0,3), ARMA12 = c(1,0,2), ARMA13 = c(1,0,3), ARMA21 = c(2,0,1))
specs_int  <- list(ARIMA112 = c(1,1,2), ARIMA113 = c(1,1,3), ARIMA211 = c(2,1,1))
r_train <- coredata(rate_train_ts)

fits  <- c(lapply(specs_diff, function(o) fit_ml(d_train, o)),
           lapply(specs_int,  function(o) fit_ml(r_train, o)))
specs <- c(specs_diff, specs_int)

#' ### AIC and residual diagnostics
#'
#' Lower AIC is better (remember the values are negative, so **more negative is better**).
#' A good model also leaves white-noise residuals: Ljung-Box p-value *above* 0.05. Jarque-Bera
#' tests residual normality (p *below* 0.05 means not normal).
diag_row <- function(fit, o) {
  r <- na.omit(fit$residuals); k <- o[1] + o[3]
  c(AIC = AIC(fit),
    LjungBox_lag6  = Box.test(r, lag = 6,  type = "Ljung", fitdf = min(k, 5))$p.value,
    LjungBox_lag12 = Box.test(r, lag = 12, type = "Ljung", fitdf = k)$p.value,
    JarqueBera     = jarque.bera.test(r)$p.value)
}
diag_table <- t(sapply(names(fits), function(m) diag_row(fits[[m]], specs[[m]])))
round(diag_table[order(diag_table[, "AIC"]), ], 4)

#+ aic-plot
aic <- sort(diag_table[, "AIC"])
par(mar = c(4, 7, 3, 1))
barplot(aic - max(aic), horiz = TRUE, las = 1, col = "steelblue",
        main = "AIC relative to the worst model (more negative = better)", xlab = "AIC difference")
par(mar = c(5, 4, 4, 2) + 0.1)

#' ## 5. Forecasting the ten held-out months
#'
#' Models on the differenced series forecast monthly *changes*, so they are scored
#' against the actual changes (first one measured from the last training month). ARIMA
#' models forecast the rate itself and are scored against the actual rates.
h <- length(rate_test)
test_change <- diff(c(tail(rate_train, 1), rate_test))
score <- function(truth, pred) c(MAE = mean(abs(truth - pred)), RMSE = sqrt(mean((truth - pred)^2)))

errs <- t(sapply(names(fits), function(m) {
  pr <- predict(fits[[m]], n.ahead = h)$pred          # $pred only (not the standard errors)
  if (m %in% names(specs_diff)) score(test_change, pr) else score(rate_test, pr)
}))
errs <- cbind(errs, AIC = diag_table[, "AIC"])
round(errs[order(errs[, "MAE"]), ], 5)

#' Naive benchmarks (a model should beat these):
rbind(`no change in the change` = score(test_change, rep(0, h)),
      `rate stays at last value` = score(rate_test, rep(tail(rate_train, 1), h)))

#+ forecast-plot
best_int <- names(specs_int)[which.min(errs[names(specs_int), "MAE"])]
fc <- predict(fits[[best_int]], n.ahead = h)
plot(test$date, rate_test, type = "b", pch = 16, col = "grey40", xlab = "month", ylab = "inflation rate",
     main = paste("Held-out months: actual vs", best_int), ylim = range(rate_test, fc$pred))
lines(test$date, fc$pred, type = "b", col = "red", lwd = 2)
legend("topleft", c("actual", "forecast"), col = c("grey40", "red"), pch = c(16, 1), lty = 1, bty = "n")

#' ## 6. Summary
#'
#' AIC and hold-out error need not agree, and with only ten test points the hold-out
#' ranking is noisy. The tables above show both so the trade-off is visible.
