#' ---
#' title: "Income classification on the UCI Adult data"
#' output: github_document
#' ---
#'
#' Predict whether a person earns more than $50K a year from census attributes
#' ([UCI Adult](https://archive.ics.uci.edu/ml/datasets/Adult), 32,561 rows).
#' Three classifiers (k-nearest neighbours, Naive Bayes, logistic regression) are
#' compared on the **same features and the same metric**: 10-fold cross-validated accuracy.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)
set.seed(527)
library(caret)
library(fastDummies)
library(boot)

#' ## 1. Load and clean
#'
#' - `native_country` is dropped.
#' - `?` in `workclass` is replaced by the most common value (`Private`); `?` in
#'   `occupation` becomes its own `Unknown` level.
#' - `education` is dropped because `education_num` encodes the same information.
col_names <- c("age", "workclass", "fnlwgt", "education", "education_num",
               "marital_status", "occupation", "relationship", "race", "sex",
               "capital_gain", "capital_loss", "hours_per_week",
               "native_country", "salary")

adult <- read.csv("data/adult.data.csv", strip.white = TRUE)
names(adult) <- col_names
adult$native_country <- NULL
adult$education      <- NULL
adult$workclass[adult$workclass == "?"]   <- "Private"
adult$occupation[adult$occupation == "?"] <- "Unknown"
adult$salary <- factor(ifelse(adult$salary == ">50K", "gt50K", "le50K"),
                       levels = c("le50K", "gt50K"))

nums <- c("age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week")
cats <- c("workclass", "marital_status", "occupation", "relationship", "race", "sex")
adult[cats] <- lapply(adult[cats], factor)

str(adult)

#' The classes are imbalanced, so a model that always answers "<=50K" is already right
#' about three quarters of the time. That is the baseline to beat:
baseline <- max(prop.table(table(adult$salary)))
round(baseline, 4)

#+ distribution
barplot(table(adult$salary), col = c("grey70", "steelblue"),
        main = "Class balance", ylab = "people")

cv10 <- trainControl(method = "cv", number = 10)
y <- adult$salary

#' ## 2. k-nearest neighbours
#'
#' Categorical variables are one-hot encoded (first level dropped), continuous
#' variables are standardised. **The label must not be part of the features**:
#' the 2018 version of this analysis accidentally left a `salary` dummy column in
#' the feature matrix, which inflated accuracy to ~98%.
knn_x <- dummy_cols(adult[, c(nums, cats)], select_columns = cats,
                    remove_first_dummy = TRUE, remove_selected_columns = TRUE)
knn_x[nums] <- scale(knn_x[nums])
stopifnot(!any(grepl("salary", names(knn_x))))     # guard against label leakage
dim(knn_x)

knn_fit <- train(knn_x, y, method = "knn", trControl = cv10,
                 tuneGrid = data.frame(k = c(1, 5, 15, 25)))
knn_fit

#+ knn-k
plot(knn_fit, main = "kNN: cross-validated accuracy by k")

#' ## 3. Naive Bayes
#'
#' Numeric variables are split at their median into "low" / "high".
median_split <- function(v) factor(ifelse(v <= median(v), "low", "high"), levels = c("low", "high"))
nb_x <- data.frame(lapply(adult[nums], median_split), adult[cats])
stopifnot(!("salary" %in% names(nb_x)))            # guard against label leakage

nb_fit <- train(nb_x, y, method = "nb", trControl = cv10,
                tuneGrid = data.frame(fL = 1, usekernel = FALSE, adjust = 1))
nb_fit

#' ## 4. Logistic regression
#'
#' Full model, then stepwise forward selection (from an age-only model) and stepwise
#' backward elimination, both by AIC.
d <- data.frame(adult[, c(nums, cats)], salary = y)
d[nums] <- scale(d[nums])

full     <- glm(salary ~ ., data = d, family = binomial())
base     <- glm(salary ~ age, data = d, family = binomial())
forward  <- step(base, scope = list(upper = full, lower = ~1), direction = "forward",  trace = FALSE)
backward <- step(full, direction = "backward", trace = FALSE)

aic <- AIC(full, forward, backward)
aic

#' Coefficients of the full model (log-odds; positive = more likely to earn >50K):
coefs <- summary(full)$coefficients
top <- head(coefs[order(-abs(coefs[, "z value"])), c("Estimate", "z value")], 12)
round(top, 2)

#+ coef-plot
par(mar = c(4, 14, 2, 1))
barplot(rev(top[, "Estimate"]), horiz = TRUE, las = 1, col = "steelblue",
        names.arg = rev(rownames(top)), cex.names = 0.7,
        main = "Strongest effects in the full logistic model", xlab = "log-odds")

#' Cross-validated accuracy (misclassification rate at a 0.5 cut-off):
misclass <- function(y, p) mean(abs(y - p) > 0.5)
cv_acc <- function(fit) 1 - cv.glm(d, fit, cost = misclass, K = 10)$delta[1]
glm_acc <- sapply(list(full = full, forward = forward, backward = backward), cv_acc)
round(glm_acc, 4)

#' ## 5. Comparison
results <- c(baseline            = baseline,
             kNN                 = max(knn_fit$results$Accuracy),
             `Naive Bayes`       = nb_fit$results$Accuracy,
             `Logistic (full)`   = glm_acc[["full"]],
             `Logistic (forward)`  = glm_acc[["forward"]],
             `Logistic (backward)` = glm_acc[["backward"]])
round(results, 4)

#+ comparison
par(mar = c(4, 10, 2, 1))
barplot(rev(results), horiz = TRUE, las = 1, xlim = c(0.6, 0.9), xpd = FALSE,
        col = c("grey70", rep("steelblue", 5)), main = "10-fold CV accuracy", xlab = "accuracy")
abline(v = baseline, lty = 2)
