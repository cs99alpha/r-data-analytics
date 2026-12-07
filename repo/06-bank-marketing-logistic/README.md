# Bank marketing - term-deposit subscription

Predict which clients subscribe to a term deposit after a telemarketing call
([UCI Bank Marketing](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing), 41,188 calls, ~11% "yes").

**Code:** [`analysis.R`](analysis.R) &nbsp;|&nbsp; **Report with plots:** [`report/analysis.md`](report/analysis.md) &nbsp;|&nbsp; **Data:** see [`data/README.md`](data/README.md)

## Approach

- Remove `duration` (only known after the call, so it would be target leakage).
- Split 70/30 **first**; balance only the training set (down-sampling); evaluate on the untouched test set.
- Logistic regression: full, stepwise forward, stepwise backward.
- Because of the class imbalance, report sensitivity, specificity, balanced accuracy and AUC rather than accuracy alone.
