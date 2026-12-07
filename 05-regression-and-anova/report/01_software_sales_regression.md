Explaining software sales with multiple regression
================
runner
2026-12-07

A computer store wants to explain biweekly software sales (`sales`) from
four predictors: number of titles displayed (`title`), display footage
(`footage`), and the current customer base of PC (`pc`) and
Apple-compatible (`apple`) computers. 52 observations.

## 1. Data and train/test split

The first 70% of rows are used for training and the rest for testing (no
shuffling).

``` r
data <- read.csv("data/software_sales.csv")
n_train <- floor(0.7 * nrow(data))
train <- data[1:n_train, ]
test  <- data[(n_train + 1):nrow(data), ]
c(train = nrow(train), test = nrow(test))
```

    ## train  test 
    ##    36    16

## 2. Exploration

``` r
pairs(train, main = "Training data: pairwise scatter plots")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/01_software_sales_regression_files/figure-gfm/pairs-1.png)<!-- -->

``` r
round(cor(train), 3)
```

    ##         sales title footage    pc apple
    ## sales   1.000 0.949   0.904 0.913 0.937
    ## title   0.949 1.000   0.909 0.940 0.962
    ## footage 0.904 0.909   1.000 0.819 0.897
    ## pc      0.913 0.940   0.819 1.000 0.898
    ## apple   0.937 0.962   0.897 0.898 1.000

All four predictors are strongly and positively correlated with sales
(and with each other, which is worth watching for in the model).

## 3. Full model

``` r
fit <- lm(sales ~ title + footage + pc + apple, data = train)
summary(fit)
```

    ## 
    ## Call:
    ## lm(formula = sales ~ title + footage + pc + apple, data = train)
    ## 
    ## Residuals:
    ##     Min      1Q  Median      3Q     Max 
    ## -8.7055 -2.4749 -0.0737  3.2688  7.4674 
    ## 
    ## Coefficients:
    ##             Estimate Std. Error t value Pr(>|t|)  
    ## (Intercept) -3.04713    8.84508  -0.345   0.7328  
    ## title        0.20057    0.24181   0.829   0.4132  
    ## footage      0.30617    0.14948   2.048   0.0491 *
    ## pc           0.07546    0.04231   1.784   0.0843 .
    ## apple        0.10252    0.07439   1.378   0.1781  
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 4.036 on 31 degrees of freedom
    ## Multiple R-squared:  0.9234, Adjusted R-squared:  0.9136 
    ## F-statistic: 93.47 on 4 and 31 DF,  p-value: < 2.2e-16

The overall F-test is highly significant, but `title` has the largest
individual p-value.

## 4. Backward elimination by p-value

``` r
fit1 <- lm(sales ~ footage + pc + apple, data = train)
summary(fit1)
```

    ## 
    ## Call:
    ## lm(formula = sales ~ footage + pc + apple, data = train)
    ## 
    ## Residuals:
    ##     Min      1Q  Median      3Q     Max 
    ## -8.2577 -3.0931 -0.2604  3.2805  7.5028 
    ## 
    ## Coefficients:
    ##             Estimate Std. Error t value Pr(>|t|)   
    ## (Intercept)  1.79572    6.61191   0.272  0.78768   
    ## footage      0.36029    0.13383   2.692  0.01120 * 
    ## pc           0.09866    0.03159   3.124  0.00378 **
    ## apple        0.14013    0.05869   2.388  0.02303 * 
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 4.016 on 32 degrees of freedom
    ## Multiple R-squared:  0.9217, Adjusted R-squared:  0.9144 
    ## F-statistic: 125.6 on 3 and 32 DF,  p-value: < 2.2e-16

All remaining terms are significant, so elimination stops here.

``` r
c(adj_R2_full = summary(fit)$adj.r.squared, adj_R2_reduced = summary(fit1)$adj.r.squared)
```

    ##    adj_R2_full adj_R2_reduced 
    ##      0.9135508      0.9143936

## 5. Forward selection by AIC

Start from a `pc`-only model and add predictors while AIC improves.

``` r
base <- lm(sales ~ pc, data = train)
fit2 <- step(base, scope = list(upper = fit, lower = ~1), direction = "forward", trace = 1)
```

    ## Start:  AIC=126.94
    ## sales ~ pc
    ## 
    ##           Df Sum of Sq     RSS    AIC
    ## + footage  1    487.12  608.03 107.76
    ## + title    1    469.08  626.07 108.81
    ## + apple    1    462.18  632.97 109.21
    ## <none>                 1095.14 126.94
    ## 
    ## Step:  AIC=107.76
    ## sales ~ pc + footage
    ## 
    ##         Df Sum of Sq    RSS    AIC
    ## + apple  1    91.949 516.08 103.86
    ## + title  1    72.228 535.80 105.21
    ## <none>               608.03 107.76
    ## 
    ## Step:  AIC=103.86
    ## sales ~ pc + footage + apple
    ## 
    ##         Df Sum of Sq    RSS    AIC
    ## <none>               516.08 103.86
    ## + title  1    11.205 504.87 105.07

``` r
formula(fit2)
```

    ## sales ~ pc + footage + apple

## 6. Residual analysis of the reduced model

``` r
res <- rstandard(fit1)
```

``` r
par(mfrow = c(2, 2))
plot(fitted(fit1), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(train$footage, res, main = "Footage vs residuals");  abline(h = 0, col = "red")
plot(train$pc,      res, main = "PC vs residuals");       abline(h = 0, col = "red")
plot(train$apple,   res, main = "Apple vs residuals");    abline(h = 0, col = "red")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/01_software_sales_regression_files/figure-gfm/residuals-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The regression assumption is about the **residuals** being normal:

``` r
qqnorm(res); qqline(res, col = "red")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/01_software_sales_regression_files/figure-gfm/qq-1.png)<!-- -->

``` r
shapiro.test(res)
```

    ## 
    ##  Shapiro-Wilk normality test
    ## 
    ## data:  res
    ## W = 0.98203, p-value = 0.8118

## 7. Prediction

Sales for a store with 80 ft of display, 400 PC customers and 215 Apple
customers (95% prediction interval):

``` r
predict(fit1, data.frame(footage = 80, pc = 400, apple = 215), interval = "prediction")
```

    ##        fit      lwr      upr
    ## 1 100.2132 91.44081 108.9855

## 8. Hold-out error

``` r
mae <- function(y, yhat) mean(abs(y - yhat))
c(reduced_model = mae(test$sales, predict(fit1, test)),
  forward_model = mae(test$sales, predict(fit2, test)),
  full_model    = mae(test$sales, predict(fit,  test)))
```

    ## reduced_model forward_model    full_model 
    ##      7.555342      7.555342      7.462291
