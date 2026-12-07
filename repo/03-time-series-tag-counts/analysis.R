#' ---
#' title: "Forecasting daily tag counts with ARIMA models"
#' output: github_document
#' ---
#'
#' Daily count of a social-media tag over about six years (2,251 observations from
#' 2004-09-01). The goal is to find an ARIMA-family model that forecasts the last 20% of
#' the series well, choosing the model orders in three independent ways and
#' evaluating with both a hold-out split and rolling-origin cross-validation.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)
library(zoo)
library(tseries)
library(forecast)
library(TSA)
library(greybox)

#' ## 1. Data and 80/20 split (in time order)
myd <- read.csv("data/TagBush.csv", stringsAsFactors = FALSE)
myd$Date <- as.Date(as.character(myd$Date), format = "%m/%d/%Y")

n       <- nrow(myd)
n_train <- floor(0.8 * n)
train   <- myd[1:n_train, ]
test    <- myd[(n_train + 1):n, ]
c(train = nrow(train), test = nrow(test))

tagcounts       <- myd$tagcounts
train_ts        <- zoo(train$tagcounts, train$Date)
test_ts         <- zoo(test$tagcounts,  test$Date)

#' ## 2. Look at the training data
#+ explore
par(mfrow = c(2, 2))
hist(train$tagcounts, prob = TRUE, xlab = "tag count", main = "Histogram")
xfit <- seq(min(train$tagcounts), max(train$tagcounts), length = 40)
lines(xfit, dnorm(xfit, mean(train$tagcounts), sd(train$tagcounts)), col = "blue", lwd = 2)
qqnorm(train$tagcounts); qqline(train$tagcounts, col = 2)
plot(train_ts, xlab = "time", ylab = "tag count", main = "Daily tag count")
acf(coredata(train_ts), lag.max = 20, main = "ACF of the raw series")
par(mfrow = c(1, 1))

#' The ACF decays slowly, so the series is not stationary. First differencing fixes that:
train_diff <- diff(train_ts)
#+ differenced
par(mfrow = c(1, 2))
plot(train_diff, xlab = "time", ylab = "change", main = "First difference")
acf(coredata(train_diff), lag.max = 20, main = "ACF of the differenced series")
par(mfrow = c(1, 1))

#' Ljung-Box test on the differenced series (H0: no serial correlation).
#' Small p-values mean there is structure left to model:
c(lag6  = Box.test(train_diff, lag = 6,  type = "Ljung")$p.value,
  lag12 = Box.test(train_diff, lag = 12, type = "Ljung")$p.value)

#' ## 3. Choosing the orders (p, q) three ways
#'
#' **(a) PACF / ACF.** The PACF suggests p = 6 or 9; the ACF suggests q = 1.
#+ pacf
pacf(coredata(train_diff), lag.max = 20, main = "PACF of the differenced series")

#' **(b) Extended ACF.** The corner of "o" marks suggests low orders (p = 1, q = 2 or 3).
eacf(coredata(train_diff))

#' **(c) `auto.arima`** (AIC criterion):
auto.arima(coredata(train_diff), max.P = 15, max.Q = 15, ic = "aic")

#' No seasonal effect is visible, so no SARIMA model is fitted.
#'
#' ## 4. Candidate models
#'
#' ARMA models are fitted on the **differenced** series; ARIMA(p,1,q) models on the raw series.
fit_ml <- function(x, o) arima(x, order = o, method = "ML")
d_train <- coredata(train_diff)
r_train <- coredata(train_ts)

specs_diff <- list(AR1 = c(1,0,0), AR5 = c(5,0,0), AR6 = c(6,0,0), AR9 = c(9,0,0),
                   MA1 = c(0,0,1), MA2 = c(0,0,2),
                   ARMA12 = c(1,0,2), ARMA61 = c(6,0,1), ARMA91 = c(9,0,1))
specs_int  <- list(ARIMA112 = c(1,1,2), ARIMA611 = c(6,1,1), ARIMA911 = c(9,1,1))

fits <- c(lapply(specs_diff, function(o) fit_ml(d_train, o)),
          lapply(specs_int,  function(o) fit_ml(r_train, o)))

#' ### Residual diagnostics
#'
#' A good model leaves residuals that look like white noise: a **Ljung-Box p-value above
#' 0.05** (no leftover autocorrelation; degrees of freedom adjusted for the fitted
#' parameters). Jarque-Bera tests normality: p below 0.05 means the residuals are *not* normal.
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

#' ## 5. Hold-out evaluation
#'
#' Every model forecasts the whole test period. Models fitted to the differenced
#' series are scored against the differenced test series (day-to-day changes, with
#' the first change measured from the last training day); the ARIMA models are
#' scored against the raw test counts.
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

#' The MAE of the differenced-series models and of the ARIMA models are on different
#' scales (changes vs. levels), so compare within each group.
#+ holdout-plot
par(mfrow = c(1, 2), mar = c(6, 4, 3, 1))
g1 <- errs[names(specs_diff), "MAE"]; g2 <- errs[names(specs_int), "MAE"]
barplot(g1, las = 2, col = "steelblue", main = "Hold-out MAE: differenced models", ylab = "MAE")
barplot(g2, las = 2, col = "darkorange", main = "Hold-out MAE: ARIMA (levels)", ylab = "MAE")
par(mfrow = c(1, 1))

#' Forecast of the best ARIMA model against what actually happened:
best_int <- names(g2)[which.min(g2)]
fc <- predict(fits[[best_int]], n.ahead = h)
#+ forecast-plot
plot(test$Date, test$tagcounts, type = "l", col = "grey50", xlab = "date", ylab = "tag count",
     main = paste("Test period: actual vs", best_int, "forecast"))
lines(test$Date, fc$pred, col = "red", lwd = 2)
legend("topright", c("actual", "forecast"), col = c("grey50", "red"), lty = 1, bty = "n")

#' ## 6. Rolling-origin evaluation (cross-validation for time series)
#'
#' Instead of one split, the models forecast 3 days ahead from each of 8 consecutive
#' origins at the end of the (differenced) series. This gives a more stable ranking.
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

#+ ro-plot
barplot(sort(ro_mae), las = 2, col = "steelblue", main = "Rolling-origin MAE (3 steps ahead, 8 origins)",
        ylab = "MAE")
