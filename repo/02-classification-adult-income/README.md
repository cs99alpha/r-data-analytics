# Income classification - UCI Adult

Predict whether a person earns more than $50K a year from census attributes
([UCI Adult](https://archive.ics.uci.edu/ml/datasets/Adult), 32,561 rows) with three classifiers
compared on the same features and the same metric.

**Code:** [`analysis.R`](analysis.R) &nbsp;|&nbsp; **Report with plots:** [`report/analysis.md`](report/analysis.md) &nbsp;|&nbsp; **Data:** `data/adult.data.csv`

| Model | Preprocessing | Evaluation |
|---|---|---|
| k-nearest neighbours | one-hot encoding, standardised numerics | 10-fold CV accuracy, tuned `k` |
| Naive Bayes | numerics split at the median | 10-fold CV accuracy |
| Logistic regression | full / stepwise forward / stepwise backward (AIC) | 10-fold CV accuracy |

The baseline to beat is the majority class (~76% "<=50K").

## A note on leakage

An earlier version of this analysis reported ~98% (kNN) and ~99.9% (Naive Bayes) accuracy. Both were artefacts:
the label had ended up in the feature matrix. The scripts now contain `stopifnot()` guards against that.
A quick scikit-learn check of the kNN case gave ~96% with the leaked column and ~80% without it.
