Polynomial regression, log transforms and one-way ANOVA
================
runner
2026-12-07

Three small, self-contained modelling problems: (1) a cubic polynomial
for energy use against temperature, (2) fuel economy against vehicle
weight and horsepower, where a log transform fixes non-constant
variance, and (3) a one-way ANOVA of clerical hours by weekday.

## 1. Energy use vs temperature: cubic polynomial

``` r
energy_temp <- read.table("data/energy_temperature.txt", header = TRUE)
```

``` r
plot(energy_temp$temp, energy_temp$energy, pch = 16, xlab = "temperature", ylab = "energy",
     main = "Energy vs temperature")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/02_energy_mileage_clerical_files/figure-gfm/energy-scatter-1.png)<!-- -->

A straight line would not fit this curve, so add squared and cubic
terms.

``` r
energy_temp$temp2 <- energy_temp$temp^2
energy_temp$temp3 <- energy_temp$temp^3
m_energy <- lm(energy ~ temp + temp2 + temp3, data = energy_temp)
summary(m_energy)
```

    ## 
    ## Call:
    ## lm(formula = energy ~ temp + temp2 + temp3, data = energy_temp)
    ## 
    ## Residuals:
    ##     Min      1Q  Median      3Q     Max 
    ## -19.159 -11.257  -2.377   9.784  26.841 
    ## 
    ## Coefficients:
    ##               Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept) -17.036232  10.115284  -1.684    0.108    
    ## temp         24.523999   3.371636   7.274 4.91e-07 ***
    ## temp2        -1.490029   0.266166  -5.598 1.77e-05 ***
    ## temp3         0.029278   0.005643   5.188 4.47e-05 ***
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 15.73 on 20 degrees of freedom
    ## Multiple R-squared:  0.9137, Adjusted R-squared:  0.9008 
    ## F-statistic: 70.62 on 3 and 20 DF,  p-value: 8.105e-11

``` r
plot(energy_temp$temp, energy_temp$energy, pch = 16, xlab = "temperature", ylab = "energy",
     main = "Cubic fit")
tt <- seq(min(energy_temp$temp), max(energy_temp$temp), length = 100)
lines(tt, predict(m_energy, data.frame(temp = tt, temp2 = tt^2, temp3 = tt^3)), col = "red", lwd = 2)
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/02_energy_mileage_clerical_files/figure-gfm/energy-fit-1.png)<!-- -->

Residual checks:

``` r
res <- rstandard(m_energy)
```

``` r
par(mfrow = c(2, 2))
plot(fitted(m_energy), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(energy_temp$temp, res, main = "Temperature vs residuals"); abline(h = 0, col = "red")
qqnorm(res); qqline(res, col = "red")
plot(cooks.distance(m_energy), type = "h", main = "Cook's distance", ylab = "distance")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/02_energy_mileage_clerical_files/figure-gfm/energy-residuals-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

Prediction with a 95% confidence interval at temperature = 10, and
influential points by Cook’s distance (rule of thumb: \> 4/n):

``` r
predict(m_energy, data.frame(temp = 10, temp2 = 100, temp3 = 1000), interval = "confidence")
```

    ##        fit      lwr      upr
    ## 1 108.4787 95.96589 120.9915

``` r
which(cooks.distance(m_energy) > 4 / nrow(energy_temp))
```

    ## 22 23 
    ## 22 23

## 2. Fuel economy: mpg ~ weight + horsepower

``` r
mileage <- read.delim("data/vehicle_mileage.txt")
m_raw <- lm(MPG ~ WT + HP, data = mileage)
summary(m_raw)
```

    ## 
    ## Call:
    ## lm(formula = MPG ~ WT + HP, data = mileage)
    ## 
    ## Residuals:
    ##      Min       1Q   Median       3Q      Max 
    ## -10.7084  -2.1636  -0.9201   0.8802  16.9040 
    ## 
    ## Coefficients:
    ##             Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept) 66.85500    2.07929  32.153  < 2e-16 ***
    ## WT          -0.99037    0.10475  -9.455 1.26e-14 ***
    ## HP          -0.02097    0.01500  -1.398    0.166    
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 4.255 on 79 degrees of freedom
    ## Multiple R-squared:  0.8235, Adjusted R-squared:  0.8191 
    ## F-statistic: 184.4 on 2 and 79 DF,  p-value: < 2.2e-16

Residuals fan out as the fitted value grows (non-constant variance):

``` r
res <- rstandard(m_raw)
par(mfrow = c(1, 3))
plot(fitted(m_raw), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(mileage$WT, res, main = "Weight vs residuals");       abline(h = 0, col = "red")
plot(mileage$HP, res, main = "Horsepower vs residuals");   abline(h = 0, col = "red")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/02_energy_mileage_clerical_files/figure-gfm/mpg-raw-residuals-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

A log transform of the response stabilises the variance:

``` r
m_log <- lm(log(MPG) ~ WT + HP, data = mileage)
summary(m_log)
```

    ## 
    ## Call:
    ## lm(formula = log(MPG) ~ WT + HP, data = mileage)
    ## 
    ## Residuals:
    ##      Min       1Q   Median       3Q      Max 
    ## -0.29269 -0.04957 -0.02358  0.03498  0.29937 
    ## 
    ## Coefficients:
    ##               Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept)  4.4993022  0.0438439 102.621  < 2e-16 ***
    ## WT          -0.0286732  0.0022087 -12.982  < 2e-16 ***
    ## HP          -0.0011710  0.0003164  -3.702 0.000395 ***
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 0.08973 on 79 degrees of freedom
    ## Multiple R-squared:  0.9152, Adjusted R-squared:  0.9131 
    ## F-statistic: 426.5 on 2 and 79 DF,  p-value: < 2.2e-16

``` r
res <- rstandard(m_log)
par(mfrow = c(1, 3))
plot(fitted(m_log), res, main = "Predicted vs residuals"); abline(h = 0, col = "red")
plot(mileage$WT, res, main = "Weight vs residuals");       abline(h = 0, col = "red")
plot(mileage$HP, res, main = "Horsepower vs residuals");   abline(h = 0, col = "red")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/02_energy_mileage_clerical_files/figure-gfm/mpg-log-residuals-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

Stepwise selection (both directions) from a weight-only model, for
comparison:

``` r
base <- lm(MPG ~ WT, data = mileage)
m_step <- step(base, scope = list(upper = m_raw, lower = ~1), direction = "both", trace = 0)
c(raw = summary(m_raw)$adj.r.squared, log = summary(m_log)$adj.r.squared,
  stepwise = summary(m_step)$adj.r.squared)
```

    ##       raw       log  stepwise 
    ## 0.8190753 0.9130868 0.8190753

(Adjusted R-squared of the log model is on the log scale, so it is not
strictly comparable with the others; the residual plots are the fairer
argument for the transform.)

## 3. One-way ANOVA: hours worked by weekday

``` r
clerical <- read.delim("data/clerical_hours.txt")
clerical$DAY <- factor(clerical$DAY)
```

``` r
boxplot(HOURS ~ DAY, data = clerical, col = "lightblue", xlab = "day", ylab = "hours",
        main = "Hours by day of week")
```

![](/home/runner/work/r-data-analytics/r-data-analytics/05-regression-and-anova/report/02_energy_mileage_clerical_files/figure-gfm/clerical-box-1.png)<!-- -->

The spread differs across days, so the day with the highest median is
not obviously the highest in mean either. Hypotheses: H0 all weekday
means are equal; Ha at least two differ.

``` r
tapply(clerical$HOURS, clerical$DAY, summary)
```

    ## $F
    ##    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    ##   95.40   97.53  104.95  106.62  116.35  120.00 
    ## 
    ## $M
    ##    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    ##    88.3   103.7   113.0   113.3   122.2   135.9 
    ## 
    ## $S
    ##    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    ##    97.3   111.4   116.5   115.9   120.5   132.1 
    ## 
    ## $T
    ##    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    ##   103.6   117.6   131.3   127.2   136.5   142.8 
    ## 
    ## $Th
    ##    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    ##    86.6    98.6   111.4   109.9   124.3   138.8 
    ## 
    ## $W
    ##    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    ##   111.7   122.1   131.2   130.0   133.9   150.4

``` r
aov_fit <- lm(HOURS ~ DAY, data = clerical)       # baseline level is the first alphabetically
summary(aov_fit)
```

    ## 
    ## Call:
    ## lm(formula = HOURS ~ DAY, data = clerical)
    ## 
    ## Residuals:
    ##     Min      1Q  Median      3Q     Max 
    ## -25.000  -9.606   1.400   9.402  28.856 
    ## 
    ## Coefficients:
    ##             Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept)  106.625      4.788  22.269  < 2e-16 ***
    ## DAYM           6.675      6.581   1.014 0.315722    
    ## DAYS           9.287      6.771   1.372 0.176846    
    ## DAYT          20.531      6.581   3.120 0.003121 ** 
    ## DAYTh          3.319      6.581   0.504 0.616367    
    ## DAYW          23.342      6.581   3.547 0.000909 ***
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 13.54 on 46 degrees of freedom
    ## Multiple R-squared:  0.3148, Adjusted R-squared:  0.2403 
    ## F-statistic: 4.227 on 5 and 46 DF,  p-value: 0.003033

``` r
anova(aov_fit)
```

    ## Analysis of Variance Table
    ## 
    ## Response: HOURS
    ##           Df Sum Sq Mean Sq F value   Pr(>F)   
    ## DAY        5 3875.9  775.17  4.2266 0.003033 **
    ## Residuals 46 8436.6  183.41                    
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

The overall F-test rejects equal means. In the regression coefficients
each day is compared with the baseline day (the intercept).
