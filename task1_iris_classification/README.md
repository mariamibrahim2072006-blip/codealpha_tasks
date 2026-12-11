# Iris Flower Classification

CodeAlpha Data Science Internship — Task 1

Mariam Ibrahim · Student ID CA/DF1/438128

## What this project does

Predicts the species of an iris flower (setosa, versicolor, virginica) from four
measurements: sepal length, sepal width, petal length and petal width.

Five classifiers are compared with 5-fold cross-validation on the training rows only, the best
one is refitted, and it is then scored once on a held-out test set of 30 flowers.

## Dataset

`iris.csv` — 150 flowers, 50 of each species, four numeric features in centimetres.
It is the copy of Fisher's iris dataset that ships with scikit-learn, which the task
explicitly allows as the data source. The Kaggle file linked in the task
(https://www.kaggle.com/datasets/saurabh00007/iriscsv) contains the same 150 records.

## Results

Cross-validation on the 120 training rows (5-fold, macro F1 so all three species count equally):

| Model | CV accuracy | CV macro F1 |
|---|---:|---:|
| Support vector machine (RBF) | 0.9667 ± 0.0167 | 0.9665 ± 0.0167 |
| Logistic regression | 0.9583 ± 0.0264 | 0.9580 ± 0.0268 |
| K-nearest neighbours (k=5) | 0.9583 ± 0.0264 | 0.9580 ± 0.0268 |
| Decision tree | 0.9500 ± 0.0167 | 0.9496 ± 0.0171 |
| Random forest (300 trees) | 0.9500 ± 0.0312 | 0.9494 ± 0.0317 |

Held-out test set (30 flowers, never used for training or model selection):

| Metric | Value |
|---|---:|
| Accuracy | 96.67% |
| Precision (macro) | 0.9697 |
| Recall (macro) | 0.9667 |
| F1 (macro) | 0.9666 |
| Misclassified | 1 of 30 |

The single error is a versicolor flower predicted as virginica — the two species that overlap
in petal size. Setosa is separated perfectly.

## What the numbers say

- Petal width and petal length carry almost all of the signal; shuffling either one costs about
  0.2 to 0.3 macro F1. Sepal length adds almost nothing once the petals are known.
- Sepal measurements alone overlap heavily between versicolor and virginica, which is why the
  models agree on setosa and differ only on the boundary between the other two.
- One pair of flowers in the data has identical measurements but a different species label, so
  a model that only sees these four features cannot reach 100%.
- The test set has 30 rows, so one error moves accuracy by 3.3 points. The ranking between the
  top three models is within noise; the choice of SVM is not evidence that it is the best
  classifier for iris data in general.

## Files

```
├── analysis.py                    # the whole analysis, runnable top to bottom
├── iris_classification.ipynb      # same code as a notebook, with all outputs and plots
├── iris.csv                       # dataset (150 flowers)
├── feature_scatter.png            # petal measurements separate the species
├── feature_distributions.png      # one boxplot per measurement
├── correlation_heatmap.png
├── model_comparison.png           # cross-validated scores of the five models
├── confusion_matrix.png           # the single test-set error
├── feature_importance.png         # permutation importance
├── metrics.json                   # every number quoted above
├── requirements.txt
└── README.md
```

Running `analysis.py` rewrites the figures and `metrics.json` in this folder.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
```

Every figure and `outputs/metrics.json` is regenerated. The random seed is fixed at 42, so the
numbers above reproduce exactly. To read the walkthrough with the plots inline, open
`iris_classification.ipynb`.

## Libraries

pandas, NumPy, scikit-learn, Matplotlib, seaborn.
