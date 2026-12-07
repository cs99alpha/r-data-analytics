Income classification on the UCI Adult data
================
runner
2026-12-07

Predict whether a person earns more than \$50K a year from census
attributes ([UCI Adult](https://archive.ics.uci.edu/ml/datasets/Adult),
32,561 rows). Three classifiers (k-nearest neighbours, Naive Bayes,
logistic regression) are compared on the **same features and the same
metric**: 10-fold cross-validated accuracy.

## 1. Load and clean

- `native_country` is dropped.
- `?` in `workclass` is replaced by the most common value (`Private`);
  `?` in `occupation` becomes its own `Unknown` level.
- `education` is dropped because `education_num` encodes the same
  information.

``` r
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
```

    ## 'data.frame':    32561 obs. of  13 variables:
    ##  $ age           : int  39 50 38 53 28 37 49 52 31 42 ...
    ##  $ workclass     : Factor w/ 8 levels "Federal-gov",..: 7 6 4 4 4 4 4 6 4 4 ...
    ##  $ fnlwgt        : int  77516 83311 215646 234721 338409 284582 160187 209642 45781 159449 ...
    ##  $ education_num : int  13 13 9 7 13 14 5 9 14 13 ...
    ##  $ marital_status: Factor w/ 7 levels "Divorced","Married-AF-spouse",..: 5 3 1 3 3 3 4 3 5 3 ...
    ##  $ occupation    : Factor w/ 15 levels "Adm-clerical",..: 1 4 6 6 10 4 8 4 10 4 ...
    ##  $ relationship  : Factor w/ 6 levels "Husband","Not-in-family",..: 2 1 2 1 6 6 2 1 2 1 ...
    ##  $ race          : Factor w/ 5 levels "Amer-Indian-Eskimo",..: 5 5 5 3 3 5 3 5 5 5 ...
    ##  $ sex           : Factor w/ 2 levels "Female","Male": 2 2 2 2 1 1 1 2 1 2 ...
    ##  $ capital_gain  : int  2174 0 0 0 0 0 0 0 14084 5178 ...
    ##  $ capital_loss  : int  0 0 0 0 0 0 0 0 0 0 ...
    ##  $ hours_per_week: int  40 13 40 40 40 40 16 45 50 40 ...
    ##  $ salary        : Factor w/ 2 levels "le50K","gt50K": 1 1 1 1 1 1 1 2 2 2 ...

The classes are imbalanced, so a model that always answers “\<=50K” is
already right about three quarters of the time. That is the baseline to
beat:

``` r
baseline <- max(prop.table(table(adult$salary)))
round(baseline, 4)
```

    ## [1] 0.7592

``` r
barplot(table(adult$salary), col = c("grey70", "steelblue"),
        main = "Class balance", ylab = "people")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/02-classification-adult-income/report/analysis_files/figure-gfm/distribution-1.png)<!-- -->

``` r
cv10 <- trainControl(method = "cv", number = 10)
y <- adult$salary
```

## 2. k-nearest neighbours

Categorical variables are one-hot encoded (first level dropped),
continuous variables are standardised. **The label must not be part of
the features**: the 2018 version of this analysis accidentally left a
`salary` dummy column in the feature matrix, which inflated accuracy to
~98%.

``` r
knn_x <- dummy_cols(adult[, c(nums, cats)], select_columns = cats,
                    remove_first_dummy = TRUE, remove_selected_columns = TRUE)
knn_x[nums] <- scale(knn_x[nums])
stopifnot(!any(grepl("salary", names(knn_x))))     # guard against label leakage
dim(knn_x)
```

    ## [1] 32561    43

``` r
knn_fit <- train(knn_x, y, method = "knn", trControl = cv10,
                 tuneGrid = data.frame(k = c(1, 5, 15, 25)))
knn_fit
```

    ## k-Nearest Neighbors 
    ## 
    ## 32561 samples
    ##    43 predictor
    ##     2 classes: 'le50K', 'gt50K' 
    ## 
    ## No pre-processing
    ## Resampling: Cross-Validated (10 fold) 
    ## Summary of sample sizes: 29305, 29305, 29305, 29305, 29305, 29305, ... 
    ## Resampling results across tuning parameters:
    ## 
    ##   k   Accuracy   Kappa    
    ##    1  0.8055341  0.4668402
    ##    5  0.8365223  0.5359636
    ##   15  0.8457050  0.5567802
    ##   25  0.8474248  0.5614717
    ## 
    ## Accuracy was used to select the optimal model using the largest value.
    ## The final value used for the model was k = 25.

``` r
plot(knn_fit, main = "kNN: cross-validated accuracy by k")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/02-classification-adult-income/report/analysis_files/figure-gfm/knn-k-1.png)<!-- -->

## 3. Naive Bayes

Numeric variables are split at their median into “low” / “high”.

``` r
median_split <- function(v) factor(ifelse(v <= median(v), "low", "high"), levels = c("low", "high"))
nb_x <- data.frame(lapply(adult[nums], median_split), adult[cats])
stopifnot(!("salary" %in% names(nb_x)))            # guard against label leakage

nb_fit <- train(nb_x, y, method = "nb", trControl = cv10,
                tuneGrid = data.frame(fL = 1, usekernel = FALSE, adjust = 1))
nb_fit
```

    ## Naive Bayes 
    ## 
    ## 32561 samples
    ##    12 predictor
    ##     2 classes: 'le50K', 'gt50K' 
    ## 
    ## No pre-processing
    ## Resampling: Cross-Validated (10 fold) 
    ## Summary of sample sizes: 29305, 29305, 29305, 29305, 29305, 29305, ... 
    ## Resampling results:
    ## 
    ##   Accuracy   Kappa    
    ##   0.7982556  0.5065812
    ## 
    ## Tuning parameter 'fL' was held constant at a value of 1
    ## Tuning
    ##  parameter 'usekernel' was held constant at a value of FALSE
    ## Tuning
    ##  parameter 'adjust' was held constant at a value of 1

## 4. Logistic regression

Full model, then stepwise forward selection (from an age-only model) and
stepwise backward elimination, both by AIC.

``` r
d <- data.frame(adult[, c(nums, cats)], salary = y)
d[nums] <- scale(d[nums])

full     <- glm(salary ~ ., data = d, family = binomial())
base     <- glm(salary ~ age, data = d, family = binomial())
forward  <- step(base, scope = list(upper = full, lower = ~1), direction = "forward",  trace = FALSE)
backward <- step(full, direction = "backward", trace = FALSE)

aic <- AIC(full, forward, backward)
aic
```

    ##          df     AIC
    ## full     44 20789.3
    ## forward  44 20789.3
    ## backward 44 20789.3

Coefficients of the full model (log-odds; positive = more likely to earn
\>50K):

``` r
coefs <- summary(full)$coefficients
top <- head(coefs[order(-abs(coefs[, "z value"])), c("Estimate", "z value")], 12)
round(top, 2)
```

    ##                                  Estimate z value
    ## capital_gain                         2.32   30.97
    ## education_num                        0.72   30.91
    ## hours_per_week                       0.37   18.69
    ## capital_loss                         0.26   17.45
    ## age                                  0.36   16.41
    ## relationshipWife                     1.33   13.03
    ## sexMale                              0.85   10.76
    ## occupationExec-managerial            0.79   10.33
    ## (Intercept)                         -3.57   -9.79
    ## workclassSelf-emp-not-inc           -0.99   -9.15
    ## marital_statusMarried-civ-spouse     2.14    8.11
    ## occupationOther-service             -0.84   -7.21

``` r
par(mar = c(4, 14, 2, 1))
barplot(rev(top[, "Estimate"]), horiz = TRUE, las = 1, col = "steelblue",
        names.arg = rev(rownames(top)), cex.names = 0.7,
        main = "Strongest effects in the full logistic model", xlab = "log-odds")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/02-classification-adult-income/report/analysis_files/figure-gfm/coef-plot-1.png)<!-- -->

Cross-validated accuracy (misclassification rate at a 0.5 cut-off):

``` r
misclass <- function(y, p) mean(abs(y - p) > 0.5)
cv_acc <- function(fit) 1 - cv.glm(d, fit, cost = misclass, K = 10)$delta[1]
glm_acc <- sapply(list(full = full, forward = forward, backward = backward), cv_acc)
round(glm_acc, 4)
```

    ##     full  forward backward 
    ##   0.8514   0.8515   0.8516

## 5. Comparison

``` r
results <- c(baseline            = baseline,
             kNN                 = max(knn_fit$results$Accuracy),
             `Naive Bayes`       = nb_fit$results$Accuracy,
             `Logistic (full)`   = glm_acc[["full"]],
             `Logistic (forward)`  = glm_acc[["forward"]],
             `Logistic (backward)` = glm_acc[["backward"]])
round(results, 4)
```

    ##            baseline                 kNN         Naive Bayes     Logistic (full) 
    ##              0.7592              0.8474              0.7983              0.8514 
    ##  Logistic (forward) Logistic (backward) 
    ##              0.8515              0.8516

``` r
par(mar = c(4, 10, 2, 1))
barplot(rev(results), horiz = TRUE, las = 1, xlim = c(0.6, 0.9), xpd = FALSE,
        col = c("grey70", rep("steelblue", 5)), main = "10-fold CV accuracy", xlab = "accuracy")
abline(v = baseline, lty = 2)
```

![](/home/runner/work/r-data-analytics/r-data-analytics/02-classification-adult-income/report/analysis_files/figure-gfm/comparison-1.png)<!-- -->
