Predicting fuel efficiency with multiple linear regression
================
runner
2026-12-07

Model the fuel efficiency (`mpg`) of 398 cars from engine and vehicle
attributes ([UCI Auto
MPG](https://archive.ics.uci.edu/ml/datasets/auto+mpg)). The aim is a
model that satisfies the regression assumptions, reached by two
independent selection methods (p-values and AIC) and validated with
cross-validation.

## 1. Load and clean

Missing `horsepower` values are coded `?`, which makes R read the column
as text. Converting to numeric turns them into `NA`; only 6 of 398 rows
are affected and the column is fairly stable, so they are replaced by
the mean.

``` r
data <- read.csv("data/AutoMPG.csv")
data$horsepower <- suppressWarnings(as.numeric(as.character(data$horsepower)))
sum(is.na(data$horsepower))
```

    ## [1] 6

``` r
data$horsepower[is.na(data$horsepower)] <- mean(data$horsepower, na.rm = TRUE)
```

`cylinders`, `year` and `origin` are discrete, so they are treated as
categories, grouped to keep the number of dummy variables small: 3-4 vs
5+ cylinders, model years 70-76 vs later, and the three origins.

``` r
data$cylinders <- factor(ifelse(data$cylinders <= 4, "cyl1", "cyl2"))
data$year      <- factor(ifelse(data$year <= 76, "yr1", "yr2"))
data$origin    <- factor(data$origin, levels = 1:3, labels = c("org1", "org2", "org3"))
summary(data)
```

    ##       mpg        cylinders   displacement     horsepower        weight    
    ##  Min.   : 9.00   cyl1:208   Min.   : 68.0   Min.   : 46.0   Min.   :1613  
    ##  1st Qu.:17.50   cyl2:190   1st Qu.:104.2   1st Qu.: 76.0   1st Qu.:2224  
    ##  Median :23.00              Median :148.5   Median : 95.0   Median :2804  
    ##  Mean   :23.51              Mean   :193.4   Mean   :104.5   Mean   :2970  
    ##  3rd Qu.:29.00              3rd Qu.:262.0   3rd Qu.:125.0   3rd Qu.:3608  
    ##  Max.   :46.60              Max.   :455.0   Max.   :230.0   Max.   :5140  
    ##   acceleration    year      origin   
    ##  Min.   : 8.00   yr1:216   org1:249  
    ##  1st Qu.:13.82   yr2:182   org2: 70  
    ##  Median :15.50             org3: 79  
    ##  Mean   :15.57                       
    ##  3rd Qu.:17.18                       
    ##  Max.   :24.80

## 2. Relationships among the numeric variables

``` r
pairs(data[, c("mpg", "displacement", "horsepower", "weight", "acceleration")],
      main = "mpg and the numeric predictors")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/01-linear-regression-autompg/report/analysis_files/figure-gfm/pairs-1.png)<!-- -->

``` r
round(cor(data[, c("mpg", "displacement", "horsepower", "weight", "acceleration")]), 3)
```

    ##                 mpg displacement horsepower weight acceleration
    ## mpg           1.000       -0.804     -0.771 -0.832        0.420
    ## displacement -0.804        1.000      0.894  0.933       -0.544
    ## horsepower   -0.771        0.894      1.000  0.861       -0.684
    ## weight       -0.832        0.933      0.861  1.000       -0.417
    ## acceleration  0.420       -0.544     -0.684 -0.417        1.000

`mpg` is strongly (negatively) related to displacement, horsepower and
weight, and only weakly related to acceleration.

## 3. Method A: backward elimination by p-value

``` r
m0 <- lm(mpg ~ cylinders + displacement + horsepower + weight + acceleration + year + origin, data = data)
summary(m0)
```

    ## 
    ## Call:
    ## lm(formula = mpg ~ cylinders + displacement + horsepower + weight + 
    ##     acceleration + year + origin, data = data)
    ## 
    ## Residuals:
    ##     Min      1Q  Median      3Q     Max 
    ## -9.9422 -2.1783 -0.0242  2.0093 13.0333 
    ## 
    ## Coefficients:
    ##                 Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept)   37.1263004  1.9707515  18.839  < 2e-16 ***
    ## cylinderscyl2 -3.8741397  0.6722394  -5.763 1.68e-08 ***
    ## displacement   0.0277988  0.0064213   4.329 1.91e-05 ***
    ## horsepower    -0.0546060  0.0132987  -4.106 4.91e-05 ***
    ## weight        -0.0051572  0.0006445  -8.002 1.42e-14 ***
    ## acceleration   0.0426020  0.0958871   0.444    0.657    
    ## yearyr2        4.9824443  0.3590108  13.878  < 2e-16 ***
    ## originorg2     2.2728926  0.5603244   4.056 6.02e-05 ***
    ## originorg3     2.7357590  0.5472530   4.999 8.73e-07 ***
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 3.335 on 389 degrees of freedom
    ## Multiple R-squared:  0.8216, Adjusted R-squared:  0.8179 
    ## F-statistic: 223.9 on 8 and 389 DF,  p-value: < 2.2e-16

The overall F-test is significant, but `acceleration` has p \> 0.05, so
it is dropped:

``` r
m02 <- update(m0, . ~ . - acceleration)
summary(m02)
```

    ## 
    ## Call:
    ## lm(formula = mpg ~ cylinders + displacement + horsepower + weight + 
    ##     year + origin, data = data)
    ## 
    ## Residuals:
    ##     Min      1Q  Median      3Q     Max 
    ## -9.9706 -2.1618 -0.0682  2.0041 13.0641 
    ## 
    ## Coefficients:
    ##                 Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept)   37.8617031  1.0685293  35.433  < 2e-16 ***
    ## cylinderscyl2 -3.8804325  0.6713983  -5.780 1.53e-08 ***
    ## displacement   0.0273462  0.0063334   4.318 2.00e-05 ***
    ## horsepower    -0.0580341  0.0108204  -5.363 1.40e-07 ***
    ## weight        -0.0050292  0.0005759  -8.732  < 2e-16 ***
    ## yearyr2        4.9772712  0.3584525  13.885  < 2e-16 ***
    ## originorg2     2.2731780  0.5597472   4.061 5.91e-05 ***
    ## originorg3     2.7289531  0.5464754   4.994 8.95e-07 ***
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 3.332 on 390 degrees of freedom
    ## Multiple R-squared:  0.8215, Adjusted R-squared:  0.8183 
    ## F-statistic: 256.4 on 7 and 390 DF,  p-value: < 2.2e-16

### Residual analysis of m02

``` r
res02 <- rstandard(m02)
```

``` r
par(mfrow = c(2, 2))
plot(fitted(m02), res02, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(data$displacement, res02, main = "Displacement vs residuals"); abline(h = 0, col = "red")
plot(data$horsepower, res02, main = "Horsepower vs residuals"); abline(h = 0, col = "red")
plot(data$weight, res02, main = "Weight vs residuals"); abline(h = 0, col = "red")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/01-linear-regression-autompg/report/analysis_files/figure-gfm/residuals-m02-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The variance is not constant and the residuals curve against the numeric
predictors, so the response and those predictors need a transformation.
A log transform of `mpg`, `displacement`, `horsepower` and `weight` is
applied.

``` r
m1 <- lm(log(mpg) ~ cylinders + log(displacement) + log(horsepower) + log(weight) + year + origin, data = data)
summary(m1)
```

    ## 
    ## Call:
    ## lm(formula = log(mpg) ~ cylinders + log(displacement) + log(horsepower) + 
    ##     log(weight) + year + origin, data = data)
    ## 
    ## Residuals:
    ##      Min       1Q   Median       3Q      Max 
    ## -0.34600 -0.07308  0.00075  0.07051  0.45924 
    ## 
    ## Coefficients:
    ##                   Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept)        8.75953    0.36876  23.754  < 2e-16 ***
    ## cylinderscyl2     -0.08590    0.02686  -3.198   0.0015 ** 
    ## log(displacement)  0.05317    0.04990   1.065   0.2873    
    ## log(horsepower)   -0.26818    0.03915  -6.849  2.9e-11 ***
    ## log(weight)       -0.59955    0.06819  -8.793  < 2e-16 ***
    ## yearyr2            0.20326    0.01264  16.078  < 2e-16 ***
    ## originorg2         0.04880    0.02089   2.337   0.0200 *  
    ## originorg3         0.05088    0.02075   2.452   0.0146 *  
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 0.1179 on 390 degrees of freedom
    ## Multiple R-squared:  0.8816, Adjusted R-squared:  0.8795 
    ## F-statistic: 414.8 on 7 and 390 DF,  p-value: < 2.2e-16

`log(displacement)` is not significant, so it is dropped:

``` r
m2 <- update(m1, . ~ . - log(displacement))
summary(m2)
```

    ## 
    ## Call:
    ## lm(formula = log(mpg) ~ cylinders + log(horsepower) + log(weight) + 
    ##     year + origin, data = data)
    ## 
    ## Residuals:
    ##      Min       1Q   Median       3Q      Max 
    ## -0.36550 -0.07361  0.00050  0.07237  0.47145 
    ## 
    ## Coefficients:
    ##                 Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept)      8.61534    0.34309  25.111  < 2e-16 ***
    ## cylinderscyl2   -0.06939    0.02194  -3.162  0.00169 ** 
    ## log(horsepower) -0.25138    0.03584  -7.013 1.03e-11 ***
    ## log(weight)     -0.55737    0.05552 -10.038  < 2e-16 ***
    ## yearyr2          0.20223    0.01261  16.041  < 2e-16 ***
    ## originorg2       0.03896    0.01873   2.080  0.03822 *  
    ## originorg3       0.04170    0.01888   2.209  0.02778 *  
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 0.1179 on 391 degrees of freedom
    ## Multiple R-squared:  0.8812, Adjusted R-squared:  0.8794 
    ## F-statistic: 483.5 on 6 and 391 DF,  p-value: < 2.2e-16

``` r
res2 <- rstandard(m2)
```

``` r
par(mfrow = c(2, 2))
plot(fitted(m2), res2, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(log(data$horsepower), res2, main = "log(horsepower) vs residuals"); abline(h = 0, col = "red")
plot(log(data$weight), res2, main = "log(weight) vs residuals"); abline(h = 0, col = "red")
qqnorm(res2); qqline(res2, col = "red")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/01-linear-regression-autompg/report/analysis_files/figure-gfm/residuals-m2-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

Constant variance and linearity now hold. Normality of the residuals:

``` r
shapiro.test(res2)
```

    ## 
    ##  Shapiro-Wilk normality test
    ## 
    ## data:  res2
    ## W = 0.99402, p-value = 0.1196

## 4. Method B: backward elimination by AIC

`step()` should reach the same models as the p-value method:

``` r
step(m0, direction = "backward", trace = 1)$call      # raw response: drops acceleration
```

    ## Start:  AIC=967.75
    ## mpg ~ cylinders + displacement + horsepower + weight + acceleration + 
    ##     year + origin
    ## 
    ##                Df Sum of Sq    RSS     AIC
    ## - acceleration  1      2.20 4329.8  965.95
    ## <none>                      4327.6  967.75
    ## - horsepower    1    187.57 4515.1  982.64
    ## - displacement  1    208.50 4536.1  984.48
    ## - origin        2    316.44 4644.0  991.84
    ## - cylinders     1    369.48 4697.0  998.36
    ## - weight        1    712.33 5039.9 1026.40
    ## - year          1   2142.71 6470.3 1125.83
    ## 
    ## Step:  AIC=965.95
    ## mpg ~ cylinders + displacement + horsepower + weight + year + 
    ##     origin
    ## 
    ##                Df Sum of Sq    RSS     AIC
    ## <none>                      4329.8  965.95
    ## - displacement  1    206.97 4536.7  982.54
    ## - origin        2    315.50 4645.3  989.95
    ## - horsepower    1    319.36 4649.1  992.28
    ## - cylinders     1    370.85 4700.6  996.66
    ## - weight        1    846.54 5176.3 1035.03
    ## - year          1   2140.52 6470.3 1123.83

    ## lm(formula = mpg ~ cylinders + displacement + horsepower + weight + 
    ##     year + origin, data = data)

``` r
m3 <- lm(log(mpg) ~ cylinders + log(displacement) + log(horsepower) + log(weight) + year + origin, data = data)
m4 <- step(m3, direction = "backward", trace = 1)     # log response: drops log(displacement)
```

    ## Start:  AIC=-1693.68
    ## log(mpg) ~ cylinders + log(displacement) + log(horsepower) + 
    ##     log(weight) + year + origin
    ## 
    ##                     Df Sum of Sq    RSS     AIC
    ## - log(displacement)  1    0.0158 5.4394 -1694.5
    ## <none>                           5.4236 -1693.7
    ## - origin             2    0.1037 5.5273 -1690.1
    ## - cylinders          1    0.1422 5.5659 -1685.4
    ## - log(horsepower)    1    0.6524 6.0761 -1650.5
    ## - log(weight)        1    1.0752 6.4988 -1623.7
    ## - year               1    3.5949 9.0185 -1493.3
    ## 
    ## Step:  AIC=-1694.53
    ## log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + 
    ##     origin
    ## 
    ##                   Df Sum of Sq    RSS     AIC
    ## <none>                         5.4394 -1694.5
    ## - origin           2    0.0892 5.5286 -1692.0
    ## - cylinders        1    0.1391 5.5785 -1686.5
    ## - log(horsepower)  1    0.6842 6.1236 -1649.4
    ## - log(weight)      1    1.4018 6.8413 -1605.3
    ## - year             1    3.5794 9.0189 -1495.3

``` r
formula(m4)
```

    ## log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + 
    ##     origin

``` r
formula(m2)
```

    ## log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + 
    ##     origin

Both methods agree on the final model:
`log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + origin`.

## 5. Cross-validation of the final model

`cv.glm()` returns the cross-validated mean squared error (on the log
scale), so the square root is the RMSE.

``` r
m5 <- glm(log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + origin, data = data)
cv <- cv.glm(data, m5, K = 10)$delta
c(MSE = cv[1], RMSE_log_mpg = sqrt(cv[1]))
```

    ##          MSE RMSE_log_mpg 
    ##   0.01409522   0.11872327

``` r
plot(data$mpg, exp(fitted(m2)), pch = 16, col = rgb(0, 0, 0, 0.4),
     xlab = "actual mpg", ylab = "fitted mpg", main = "Final model: fitted vs actual")
abline(0, 1, col = "red", lwd = 2)
```

![](/home/runner/work/r-data-analytics/r-data-analytics/01-linear-regression-autompg/report/analysis_files/figure-gfm/fit-plot-1.png)<!-- -->
