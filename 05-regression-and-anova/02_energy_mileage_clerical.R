#' ---
#' title: "Polynomial regression, log transforms and one-way ANOVA"
#' output: github_document
#' ---
#'
#' Three small, self-contained modelling problems:
#' (1) a cubic polynomial for energy use against temperature,
#' (2) fuel economy against vehicle weight and horsepower, where a log transform fixes
#' non-constant variance, and
#' (3) a one-way ANOVA of clerical hours by weekday.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)

#' ## 1. Energy use vs temperature: cubic polynomial
energy_temp <- read.table("data/energy_temperature.txt", header = TRUE)
#+ energy-scatter
plot(energy_temp$temp, energy_temp$energy, pch = 16, xlab = "temperature", ylab = "energy",
     main = "Energy vs temperature")

#' A straight line would not fit this curve, so add squared and cubic terms.
energy_temp$temp2 <- energy_temp$temp^2
energy_temp$temp3 <- energy_temp$temp^3
m_energy <- lm(energy ~ temp + temp2 + temp3, data = energy_temp)
summary(m_energy)

#+ energy-fit
plot(energy_temp$temp, energy_temp$energy, pch = 16, xlab = "temperature", ylab = "energy",
     main = "Cubic fit")
tt <- seq(min(energy_temp$temp), max(energy_temp$temp), length = 100)
lines(tt, predict(m_energy, data.frame(temp = tt, temp2 = tt^2, temp3 = tt^3)), col = "red", lwd = 2)

#' Residual checks:
res <- rstandard(m_energy)
#+ energy-residuals
par(mfrow = c(2, 2))
plot(fitted(m_energy), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(energy_temp$temp, res, main = "Temperature vs residuals"); abline(h = 0, col = "red")
qqnorm(res); qqline(res, col = "red")
plot(cooks.distance(m_energy), type = "h", main = "Cook's distance", ylab = "distance")
par(mfrow = c(1, 1))

#' Prediction with a 95% confidence interval at temperature = 10, and influential points
#' by Cook's distance (rule of thumb: > 4/n):
predict(m_energy, data.frame(temp = 10, temp2 = 100, temp3 = 1000), interval = "confidence")
which(cooks.distance(m_energy) > 4 / nrow(energy_temp))

#' ## 2. Fuel economy: mpg ~ weight + horsepower
mileage <- read.delim("data/vehicle_mileage.txt")
m_raw <- lm(MPG ~ WT + HP, data = mileage)
summary(m_raw)

#' Residuals fan out as the fitted value grows (non-constant variance):
#+ mpg-raw-residuals
res <- rstandard(m_raw)
par(mfrow = c(1, 3))
plot(fitted(m_raw), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(mileage$WT, res, main = "Weight vs residuals");       abline(h = 0, col = "red")
plot(mileage$HP, res, main = "Horsepower vs residuals");   abline(h = 0, col = "red")
par(mfrow = c(1, 1))

#' A log transform of the response stabilises the variance:
m_log <- lm(log(MPG) ~ WT + HP, data = mileage)
summary(m_log)
#+ mpg-log-residuals
res <- rstandard(m_log)
par(mfrow = c(1, 3))
plot(fitted(m_log), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(mileage$WT, res, main = "Weight vs residuals");       abline(h = 0, col = "red")
plot(mileage$HP, res, main = "Horsepower vs residuals");   abline(h = 0, col = "red")
par(mfrow = c(1, 1))

#' Stepwise selection (both directions) from a weight-only model, for comparison:
base <- lm(MPG ~ WT, data = mileage)
m_step <- step(base, scope = list(upper = m_raw, lower = ~1), direction = "both", trace = 0)
c(raw = summary(m_raw)$adj.r.squared, log = summary(m_log)$adj.r.squared,
  stepwise = summary(m_step)$adj.r.squared)

#' (Adjusted R-squared of the log model is on the log scale, so it is not strictly comparable
#' with the others; the residual plots are the fairer argument for the transform.)
#'
#' ## 3. One-way ANOVA: hours worked by weekday
clerical <- read.delim("data/clerical_hours.txt")
clerical$DAY <- factor(clerical$DAY)
#+ clerical-box
boxplot(HOURS ~ DAY, data = clerical, col = "lightblue", xlab = "day", ylab = "hours",
        main = "Hours by day of week")

#' The spread differs across days, so the day with the highest median is not obviously
#' the highest in mean either. Hypotheses: H0 all weekday means are equal; Ha at least two differ.
tapply(clerical$HOURS, clerical$DAY, summary)
aov_fit <- lm(HOURS ~ DAY, data = clerical)       # baseline level is the first alphabetically
summary(aov_fit)
anova(aov_fit)

#' The overall F-test rejects equal means. In the regression coefficients each day is
#' compared with the baseline day (the intercept).
