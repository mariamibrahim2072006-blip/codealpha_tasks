# CodeAlpha Data Science Internship - Task Submissions

Mariam Ibrahim · Registration No. CA/DF1/438128 · Data Science batch, 20 November to 20 December 2026

Three of the four Data Science tasks from the task document are completed here (the document asks
for any two or three). Each folder is a self-contained project with its own README, a runnable
script, an executed notebook with all outputs, the dataset, and the figures the run produces.

| Folder | Official task | What it does | Headline result |
|---|---|---|---|
| `task1_iris_classification` | Task 1: Iris Flower Classification | Classifies iris species from four measurements, comparing five classifiers | 96.67% accuracy on a held-out 30-flower test set, 1 error |
| `task2_unemployment_analysis` | Task 2: Unemployment Analysis with Python | Cleans and explores India's monthly unemployment data and measures the Covid-19 shock | Mean unemployment 9.51% before the lockdown to 17.77% during it (+8.26 points, +86.9%) |
| `task4_sales_prediction` | Task 4: Sales Prediction using Python | Predicts sales from TV, radio and newspaper advertising spend | Random forest on engineered features: test MAE 0.42 thousand units, R-squared 0.9911 |

The form has three task slots; the third slot here is the official Task 4 (Sales Prediction).

## Running any project

```bash
cd task1_iris_classification        # or task2_... / task4_...
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
```

Each run rewrites that folder's figures and its `metrics.json` / `insights.json`. Random seeds are
fixed, so the published numbers reproduce. The notebooks are the same code with outputs already
saved, readable directly on GitHub.

## Tools used

Python 3.10, pandas, NumPy, scikit-learn, statsmodels, Matplotlib, seaborn, Jupyter.
