#' ---
#' title: "Bank telemarketing: who subscribes to a term deposit?"
#' output: github_document
#' ---
#'
#' Predict whether a client subscribes to a term deposit after a telemarketing call
#' ([UCI Bank Marketing](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing),
#' 41,188 calls). Only about 11% of calls end in a "yes", so the evaluation has to be
#' designed with that imbalance in mind.
#'
#+ setup, include=FALSE
knitr::opts_chunk$set(fig.width = 8, fig.height = 5, dpi = 110, message = FALSE, warning = FALSE)
set.seed(527)
library(caret)
library(pROC)

#' ## 1. Data
#'
#' `duration` (length of the call) is **removed**: it is only known after the call ends and
#' almost determines the outcome (a call of 0 seconds is always a "no"), so a model using it
#' could not be used to decide whom to call. Very rare factor levels (< 200 rows) are merged
#' into "other" so that every level is seen in training; this also removes `default`, which
#' is "yes" for only 3 clients.
bank <- read.csv("data/bank-additional-full.csv", sep = ";", stringsAsFactors = TRUE)
bank$duration <- NULL
bank$y <- factor(bank$y, levels = c("no", "yes"))

lump <- function(f, min_n = 200) {
  f <- factor(f)
  small <- names(which(table(f) < min_n))
  if (length(small)) levels(f)[levels(f) %in% small] <- "other"
  f
}
fac <- names(bank)[sapply(bank, is.factor) & names(bank) != "y"]
bank[fac] <- lapply(bank[fac], lump)
bank$default <- NULL
dim(bank)

#+ balance
barplot(table(bank$y), col = c("grey70", "steelblue"), main = "Outcome of the calls", ylab = "calls")
round(prop.table(table(bank$y)), 3)

#' ## 2. Train / test split, then balance the training set only
#'
#' 70% of the calls train the model; 30% are kept untouched, with the natural 11% "yes" rate,
#' to evaluate it. The training set is balanced by **down-sampling the majority class**
#' (up-sampling before splitting or cross-validating would put copies of the same call in
#' both training and validation data).
idx   <- createDataPartition(bank$y, p = 0.7, list = FALSE)
train <- bank[idx, ]
test  <- bank[-idx, ]
train_bal <- downSample(x = train[, names(train) != "y"], y = train$y, yname = "y")
train_bal <- droplevels(train_bal)
rbind(train = table(train$y), balanced_train = table(train_bal$y), test = table(test$y))

#' ## 3. Logistic regression: full, forward, backward
full     <- glm(y ~ ., data = train_bal, family = binomial())
base     <- glm(y ~ age, data = train_bal, family = binomial())
forward  <- step(base, scope = list(upper = full, lower = ~1), direction = "forward",  trace = FALSE)
backward <- step(full, direction = "backward", trace = FALSE)
models <- list(full = full, forward = forward, backward = backward)

#' AIC and number of fitted coefficients (smaller models are easier to explain):
data.frame(AIC = sapply(models, AIC), coefficients = sapply(models, function(m) length(coef(m))))

#' The strongest effects in the forward model, as odds ratios (> 1 raises the chance of
#' a "yes", < 1 lowers it):
co  <- summary(forward)$coefficients
top <- head(co[order(-abs(co[, "z value"])), ], 12)
round(cbind(odds_ratio = exp(top[, "Estimate"]), z = top[, "z value"]), 3)

#+ odds-ratios
par(mar = c(4, 13, 3, 1))
barplot(rev(top[, "Estimate"]), horiz = TRUE, las = 1, cex.names = 0.7,
        names.arg = rev(rownames(top)), col = ifelse(rev(top[, "Estimate"]) > 0, "steelblue", "firebrick"),
        main = "Strongest effects (log-odds), forward model", xlab = "log-odds")
par(mar = c(5, 4, 4, 2) + 0.1)

#' ## 4. Evaluation on the untouched test set
#'
#' Plain accuracy is misleading here (answering "no" every time scores ~89%), so sensitivity,
#' specificity, balanced accuracy and AUC are reported.
evaluate <- function(model) {
  prob <- predict(model, test, type = "response")
  pred <- factor(ifelse(prob > 0.5, "yes", "no"), levels = c("no", "yes"))
  cm <- confusionMatrix(pred, test$y, positive = "yes")
  c(accuracy = unname(cm$overall["Accuracy"]),
    sensitivity = unname(cm$byClass["Sensitivity"]),
    specificity = unname(cm$byClass["Specificity"]),
    balanced_accuracy = unname(cm$byClass["Balanced Accuracy"]),
    AUC = as.numeric(auc(roc(test$y, prob, levels = c("no", "yes"), direction = "<", quiet = TRUE))))
}
perf <- t(sapply(models, evaluate))
round(perf, 4)

#+ roc
cols <- c(full = "red", forward = "blue", backward = "darkgreen")
for (m in names(models)) {
  r <- roc(test$y, predict(models[[m]], test, type = "response"),
           levels = c("no", "yes"), direction = "<", quiet = TRUE)
  if (m == "full") plot(r, col = cols[m], main = "ROC curves on the test set") else lines(r, col = cols[m])
}
legend("bottomright", legend = names(cols), col = cols, lwd = 2, bty = "n")

#' The three models are very close: the simpler forward and backward models give up almost
#' nothing against the full model, which is the usual argument for preferring them.
