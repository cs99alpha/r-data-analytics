Bank telemarketing: who subscribes to a term deposit?
================
runner
2026-12-07

Predict whether a client subscribes to a term deposit after a
telemarketing call ([UCI Bank
Marketing](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing),
41,188 calls). Only about 11% of calls end in a “yes”, so the evaluation
has to be designed with that imbalance in mind.

## 1. Data

`duration` (length of the call) is **removed**: it is only known after
the call ends and almost determines the outcome (a call of 0 seconds is
always a “no”), so a model using it could not be used to decide whom to
call. Very rare factor levels (\< 200 rows) are merged into “other” so
that every level is seen in training; this also removes `default`, which
is “yes” for only 3 clients.

``` r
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
```

    ## [1] 41188    19

``` r
barplot(table(bank$y), col = c("grey70", "steelblue"), main = "Outcome of the calls", ylab = "calls")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/06-bank-marketing-logistic/report/analysis_files/figure-gfm/balance-1.png)<!-- -->

``` r
round(prop.table(table(bank$y)), 3)
```

    ## 
    ##    no   yes 
    ## 0.887 0.113

## 2. Train / test split, then balance the training set only

70% of the calls train the model; 30% are kept untouched, with the
natural 11% “yes” rate, to evaluate it. The training set is balanced by
**down-sampling the majority class** (up-sampling before splitting or
cross-validating would put copies of the same call in both training and
validation data).

``` r
idx   <- createDataPartition(bank$y, p = 0.7, list = FALSE)
train <- bank[idx, ]
test  <- bank[-idx, ]
train_bal <- downSample(x = train[, names(train) != "y"], y = train$y, yname = "y")
train_bal <- droplevels(train_bal)
rbind(train = table(train$y), balanced_train = table(train_bal$y), test = table(test$y))
```

    ##                   no  yes
    ## train          25584 3248
    ## balanced_train  3248 3248
    ## test           10964 1392

## 3. Logistic regression: full, forward, backward

``` r
full     <- glm(y ~ ., data = train_bal, family = binomial())
base     <- glm(y ~ age, data = train_bal, family = binomial())
forward  <- step(base, scope = list(upper = full, lower = ~1), direction = "forward",  trace = FALSE)
backward <- step(full, direction = "backward", trace = FALSE)
models <- list(full = full, forward = forward, backward = backward)
```

AIC and number of fitted coefficients (smaller models are easier to
explain):

``` r
data.frame(AIC = sapply(models, AIC), coefficients = sapply(models, function(m) length(coef(m))))
```

    ##               AIC coefficients
    ## full     7060.653           51
    ## forward  7077.032           33
    ## backward 7041.620           34

The strongest effects in the forward model, as odds ratios (\> 1 raises
the chance of a “yes”, \< 1 lowers it):

``` r
co  <- summary(forward)$coefficients
top <- head(co[order(-abs(co[, "z value"])), ], 12)
round(cbind(odds_ratio = exp(top[, "Estimate"]), z = top[, "z value"]), 3)
```

    ##                       odds_ratio       z
    ## (Intercept)         8.211425e+25  19.956
    ## nr.employed         9.890000e-01 -18.687
    ## monthmay            5.320000e-01  -5.450
    ## poutcomenonexistent 1.631000e+00   4.894
    ## contacttelephone    6.880000e-01  -3.810
    ## campaign            9.550000e-01  -3.431
    ## monthmar            2.073000e+00   3.276
    ## jobblue-collar      7.800000e-01  -2.812
    ## jobretired          1.583000e+00   2.798
    ## poutcomesuccess     3.187000e+00   2.698
    ## day_of_weekmon      7.850000e-01  -2.557
    ## monthjun            1.391000e+00   2.341

``` r
par(mar = c(4, 13, 3, 1))
barplot(rev(top[, "Estimate"]), horiz = TRUE, las = 1, cex.names = 0.7,
        names.arg = rev(rownames(top)), col = ifelse(rev(top[, "Estimate"]) > 0, "steelblue", "firebrick"),
        main = "Strongest effects (log-odds), forward model", xlab = "log-odds")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/06-bank-marketing-logistic/report/analysis_files/figure-gfm/odds-ratios-1.png)<!-- -->

``` r
par(mar = c(5, 4, 4, 2) + 0.1)
```

## 4. Evaluation on the untouched test set

Plain accuracy is misleading here (answering “no” every time scores
~89%), so sensitivity, specificity, balanced accuracy and AUC are
reported.

``` r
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
```

    ##          accuracy sensitivity specificity balanced_accuracy    AUC
    ## full       0.8211      0.6509      0.8427            0.7468 0.7988
    ## forward    0.8158      0.6466      0.8373            0.7419 0.7940
    ## backward   0.8223      0.6523      0.8439            0.7481 0.7990

``` r
cols <- c(full = "red", forward = "blue", backward = "darkgreen")
for (m in names(models)) {
  r <- roc(test$y, predict(models[[m]], test, type = "response"),
           levels = c("no", "yes"), direction = "<", quiet = TRUE)
  if (m == "full") plot(r, col = cols[m], main = "ROC curves on the test set") else lines(r, col = cols[m])
}
legend("bottomright", legend = names(cols), col = cols, lwd = 2, bty = "n")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/06-bank-marketing-logistic/report/analysis_files/figure-gfm/roc-1.png)<!-- -->

The three models are very close: the simpler forward and backward models
give up almost nothing against the full model, which is the usual
argument for preferring them.
