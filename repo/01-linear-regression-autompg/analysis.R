#' ---
#' title: "Predicting fuel efficiency with multiple linear regression"
#' output: github_document
#' ---
#'
#' Model the fuel efficiency (`mpg`) of 398 cars from engine and vehicle attributes
#' ([UCI Auto MPG](https://archive.ics.uci.edu/ml/datasets/auto+mpg)). The aim is a model
#' that satisfies the regression assumptions, reached by two independent selection
#' methods (p-values and AIC) and validated with cross-validation.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)
library(boot)

#' ## 1. Load and clean
#'
#' Missing `horsepower` values are coded `?`, which makes R read the column as text.
#' Converting to numeric turns them into `NA`; only 6 of 398 rows are affected and the
#' column is fairly stable, so they are replaced by the mean.
data <- read.csv("data/AutoMPG.csv")
data$horsepower <- suppressWarnings(as.numeric(as.character(data$horsepower)))
sum(is.na(data$horsepower))
data$horsepower[is.na(data$horsepower)] <- mean(data$horsepower, na.rm = TRUE)

#' `cylinders`, `year` and `origin` are discrete, so they are treated as categories,
#' grouped to keep the number of dummy variables small: 3-4 vs 5+ cylinders, model years
#' 70-76 vs later, and the three origins.
data$cylinders <- factor(ifelse(data$cylinders <= 4, "cyl1", "cyl2"))
data$year      <- factor(ifelse(data$year <= 76, "yr1", "yr2"))
data$origin    <- factor(data$origin, levels = 1:3, labels = c("org1", "org2", "org3"))
summary(data)

#' ## 2. Relationships among the numeric variables
#+ pairs
pairs(data[, c("mpg", "displacement", "horsepower", "weight", "acceleration")],
      main = "mpg and the numeric predictors")
round(cor(data[, c("mpg", "displacement", "horsepower", "weight", "acceleration")]), 3)

#' `mpg` is strongly (negatively) related to displacement, horsepower and weight, and only
#' weakly related to acceleration.
#'
#' ## 3. Method A: backward elimination by p-value
m0 <- lm(mpg ~ cylinders + displacement + horsepower + weight + acceleration + year + origin, data = data)
summary(m0)

#' The overall F-test is significant, but `acceleration` has p > 0.05, so it is dropped:
m02 <- update(m0, . ~ . - acceleration)
summary(m02)

#' ### Residual analysis of m02
res02 <- rstandard(m02)
#+ residuals-m02
par(mfrow = c(2, 2))
plot(fitted(m02), res02, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(data$displacement, res02, main = "Displacement vs residuals"); abline(h = 0, col = "red")
plot(data$horsepower, res02, main = "Horsepower vs residuals"); abline(h = 0, col = "red")
plot(data$weight, res02, main = "Weight vs residuals"); abline(h = 0, col = "red")
par(mfrow = c(1, 1))

#' The variance is not constant and the residuals curve against the numeric predictors, so
#' the response and those predictors need a transformation. A log transform of `mpg`,
#' `displacement`, `horsepower` and `weight` is applied.
m1 <- lm(log(mpg) ~ cylinders + log(displacement) + log(horsepower) + log(weight) + year + origin, data = data)
summary(m1)

#' `log(displacement)` is not significant, so it is dropped:
m2 <- update(m1, . ~ . - log(displacement))
summary(m2)

res2 <- rstandard(m2)
#+ residuals-m2
par(mfrow = c(2, 2))
plot(fitted(m2), res2, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(log(data$horsepower), res2, main = "log(horsepower) vs residuals"); abline(h = 0, col = "red")
plot(log(data$weight), res2, main = "log(weight) vs residuals"); abline(h = 0, col = "red")
qqnorm(res2); qqline(res2, col = "red")
par(mfrow = c(1, 1))

#' Constant variance and linearity now hold. Normality of the residuals:
shapiro.test(res2)

#' ## 4. Method B: backward elimination by AIC
#'
#' `step()` should reach the same models as the p-value method:
step(m0, direction = "backward", trace = 1)$call      # raw response: drops acceleration
m3 <- lm(log(mpg) ~ cylinders + log(displacement) + log(horsepower) + log(weight) + year + origin, data = data)
m4 <- step(m3, direction = "backward", trace = 1)     # log response: drops log(displacement)
formula(m4)
formula(m2)

#' Both methods agree on the final model:
#' `log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + origin`.
#'
#' ## 5. Cross-validation of the final model
#'
#' `cv.glm()` returns the cross-validated mean squared error (on the log scale), so the
#' square root is the RMSE.
m5 <- glm(log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + origin, data = data)
cv <- cv.glm(data, m5, K = 10)$delta
c(MSE = cv[1], RMSE_log_mpg = sqrt(cv[1]))

#+ fit-plot
plot(data$mpg, exp(fitted(m2)), pch = 16, col = rgb(0, 0, 0, 0.4),
     xlab = "actual mpg", ylab = "fitted mpg", main = "Final model: fitted vs actual")
abline(0, 1, col = "red", lwd = 2)
