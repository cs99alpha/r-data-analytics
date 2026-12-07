#' ---
#' title: "Explaining software sales with multiple regression"
#' output: github_document
#' ---
#'
#' A computer store wants to explain biweekly software sales (`sales`) from four predictors:
#' number of titles displayed (`title`), display footage (`footage`), and the current
#' customer base of PC (`pc`) and Apple-compatible (`apple`) computers. 52 observations.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)

#' ## 1. Data and train/test split
#'
#' The first 70% of rows are used for training and the rest for testing (no shuffling).
data <- read.csv("data/software_sales.csv")
n_train <- floor(0.7 * nrow(data))
train <- data[1:n_train, ]
test  <- data[(n_train + 1):nrow(data), ]
c(train = nrow(train), test = nrow(test))

#' ## 2. Exploration
#+ pairs
pairs(train, main = "Training data: pairwise scatter plots")
round(cor(train), 3)

#' All four predictors are strongly and positively correlated with sales (and with
#' each other, which is worth watching for in the model).
#'
#' ## 3. Full model
fit <- lm(sales ~ title + footage + pc + apple, data = train)
summary(fit)

#' The overall F-test is highly significant, but `title` has the largest individual p-value.
#'
#' ## 4. Backward elimination by p-value
fit1 <- lm(sales ~ footage + pc + apple, data = train)
summary(fit1)

#' All remaining terms are significant, so elimination stops here.
c(adj_R2_full = summary(fit)$adj.r.squared, adj_R2_reduced = summary(fit1)$adj.r.squared)

#' ## 5. Forward selection by AIC
#'
#' Start from a `pc`-only model and add predictors while AIC improves.
base <- lm(sales ~ pc, data = train)
fit2 <- step(base, scope = list(upper = fit, lower = ~1), direction = "forward", trace = 1)
formula(fit2)

#' ## 6. Residual analysis of the reduced model
res <- rstandard(fit1)
#+ residuals
par(mfrow = c(2, 2))
plot(fitted(fit1), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(train$footage, res, main = "Footage vs residuals");  abline(h = 0, col = "red")
plot(train$pc,      res, main = "PC vs residuals");       abline(h = 0, col = "red")
plot(train$apple,   res, main = "Apple vs residuals");    abline(h = 0, col = "red")
par(mfrow = c(1, 1))

#' The regression assumption is about the **residuals** being normal:
#+ qq
qqnorm(res); qqline(res, col = "red")
shapiro.test(res)

#' ## 7. Prediction
#'
#' Sales for a store with 80 ft of display, 400 PC customers and 215 Apple customers
#' (95% prediction interval):
predict(fit1, data.frame(footage = 80, pc = 400, apple = 215), interval = "prediction")

#' ## 8. Hold-out error
mae <- function(y, yhat) mean(abs(y - yhat))
c(reduced_model = mae(test$sales, predict(fit1, test)),
  forward_model = mae(test$sales, predict(fit2, test)),
  full_model    = mae(test$sales, predict(fit,  test)))
