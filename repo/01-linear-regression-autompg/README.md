# Multiple linear regression - Auto MPG

Model the fuel efficiency of 398 cars from engine and vehicle attributes
([UCI Auto MPG](https://archive.ics.uci.edu/ml/datasets/auto+mpg)).

**Code:** [`analysis.R`](analysis.R) &nbsp;|&nbsp; **Report with plots:** [`report/analysis.md`](report/analysis.md) &nbsp;|&nbsp; **Data:** `data/AutoMPG.csv`

## Approach

1. Clean: mean-impute 6 missing `horsepower` values; treat `cylinders`, `year`, `origin` as categories.
2. Build the model two independent ways - backward elimination by **p-value** and by **AIC** - and check that they agree.
3. Residual analysis shows non-constant variance and curvature on the raw scale, which a **log transform** of
   `mpg`, `displacement`, `horsepower` and `weight` fixes.
4. Validate with 10-fold cross-validation and a Shapiro-Wilk test on the residuals.

Final model: `log(mpg) ~ cylinders + log(horsepower) + log(weight) + year + origin`.

## Notes

- Cross-validated error from `cv.glm()` is a mean squared error (on the log scale); the report also shows its square root.
- Mean imputation is fine for 6 / 398 values; more missingness would call for model-based imputation.
