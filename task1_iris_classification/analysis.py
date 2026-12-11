# %% [markdown]
# # Iris Flower Classification
#
# CodeAlpha Data Science internship, Task 1.
#
# **Goal:** train a machine learning model that identifies the species of an iris flower
# (setosa, versicolor, virginica) from four measurements: sepal length, sepal width,
# petal length and petal width.
#
# **Data:** 150 flowers, 50 of each species, four numeric features in centimetres
# (`data/iris.csv`, the copy shipped with scikit-learn, which is Fisher's original dataset).
#
# **Plan:** inspect the data, look at how the species separate, compare five classifiers with
# cross-validation on the training split only, then evaluate the winner once on a held-out
# test set it has never seen.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_PATH = ROOT / "iris.csv"
OUT = ROOT  # figures and result files are written next to the script

IN_NOTEBOOK = "__file__" not in globals()


def save_figure(fig, name: str) -> None:
    """Write a figure into outputs/, and free it when this runs as a plain script."""
    fig.savefig(OUT / name, bbox_inches="tight")
    if not IN_NOTEBOOK:
        plt.close(fig)


sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120
pd.set_option("display.width", 120)

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
TARGET = "Species"

# %% [markdown]
# ## 1. Load and inspect the data

# %%
df = pd.read_csv(DATA_PATH)
print(f"Rows: {df.shape[0]}, columns: {df.shape[1]}")
print(df.head(), "\n")
print(df.dtypes.to_string(), "\n")
print("Missing values per column:")
print(df.isna().sum().to_string(), "\n")
print(f"Fully duplicated rows: {df.duplicated().sum()}")
print(f"Duplicated feature profiles (measurements only): {df.duplicated(subset=FEATURES).sum()}")

# %%
df[FEATURES].describe().round(2)

# %%
df[TARGET].value_counts().rename("count").to_frame().assign(
    share=lambda d: (d["count"] / d["count"].sum()).round(3)
)

# %% [markdown]
# The data is complete: no missing cells, and the three classes are balanced at 50 rows each.
# One pair of flowers shares the same four measurements while belonging to different species,
# which puts a hard ceiling of 149/150 on any model that only sees these features.

# %% [markdown]
# ## 2. Exploratory analysis
#
# How well do the four measurements separate the three species?

# %%
means = df.groupby(TARGET)[FEATURES].mean().round(2)
means

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (x, y) in zip(axes, [("SepalLengthCm", "SepalWidthCm"), ("PetalLengthCm", "PetalWidthCm")]):
    sns.scatterplot(data=df, x=x, y=y, hue=TARGET, s=60, ax=ax, edgecolor="white")
    ax.set_title(f"{x} vs {y}")
fig.suptitle("Sepal measurements overlap; petal measurements separate the species", y=1.02)
fig.tight_layout()
save_figure(fig, "feature_scatter.png")

# %%
corr = df[FEATURES].corr().round(2)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(corr, annot=True, cmap="vlag", vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Correlation between measurements")
fig.tight_layout()
save_figure(fig, "correlation_heatmap.png")
corr

# %%
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, col in zip(axes, FEATURES):
    sns.boxplot(data=df, x=TARGET, y=col, ax=ax, hue=TARGET, legend=False)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
save_figure(fig, "feature_distributions.png")

# %% [markdown]
# Petal length and petal width do most of the work: setosa is completely separated, and
# versicolor and virginica overlap a little. Sepal width is the weakest feature, and sepal
# length and petal length are strongly correlated (r above 0.87), so models that assume
# independent features are at a mild disadvantage.

# %% [markdown]
# ## 3. Train / test split
#
# The split is stratified so both sides keep the 50/50/50 class balance, and the test set is
# set aside now: every comparison below happens on the training data only.

# %%
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Training rows: {len(X_train)}  |  Test rows: {len(X_test)}")
print(y_train.value_counts().to_string())

# %% [markdown]
# ## 4. Compare candidate models
#
# Five classifiers, each wrapped in a pipeline with `StandardScaler` so scaling is fitted on
# the training fold only. Five-fold stratified cross-validation on the training rows, scoring
# macro F1 (all three species count equally) with accuracy reported alongside.

# %%
candidates = {
    "Logistic regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "K-nearest neighbours": KNeighborsClassifier(n_neighbors=5),
    "Support vector machine": SVC(kernel="rbf", random_state=RANDOM_STATE),
    "Decision tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, model in candidates.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    scores = cross_validate(
        pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=-1
    )
    rows.append(
        {
            "model": name,
            "cv_accuracy_mean": scores["test_accuracy"].mean(),
            "cv_accuracy_std": scores["test_accuracy"].std(),
            "cv_f1_macro_mean": scores["test_f1_macro"].mean(),
            "cv_f1_macro_std": scores["test_f1_macro"].std(),
        }
    )

comparison = pd.DataFrame(rows).sort_values("cv_f1_macro_mean", ascending=False).reset_index(drop=True)
comparison.round(4)

# %%
fig, ax = plt.subplots(figsize=(8, 4))
order = comparison.sort_values("cv_f1_macro_mean")
ax.barh(order["model"], order["cv_f1_macro_mean"], xerr=order["cv_f1_macro_std"], color="#3d7ea6")
ax.set_xlim(0.8, 1.0)
ax.set_xlabel("5-fold CV macro F1 (training data)")
ax.set_title("Model comparison")
fig.tight_layout()
save_figure(fig, "model_comparison.png")

# %% [markdown]
# ## 5. Final model on the held-out test set
#
# The best cross-validated model is refitted on all training rows and scored once on the 30
# flowers it has never seen.

# %%
best_name = comparison.loc[0, "model"]
best_model = candidates[best_name]
final_pipe = Pipeline([("scaler", StandardScaler()), ("model", best_model)])
final_pipe.fit(X_train, y_train)
y_pred = final_pipe.predict(X_test)

metrics = {
    "model": best_name,
    "random_state": RANDOM_STATE,
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "test_precision_macro": round(float(precision_score(y_test, y_pred, average="macro")), 4),
    "test_recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 4),
    "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
    "test_errors": int((y_test != y_pred).sum()),
    "cv_table": comparison.round(4).to_dict(orient="records"),
}
print(f"Selected model: {best_name}")
print(f"Test accuracy: {metrics['test_accuracy']:.4f}  |  macro F1: {metrics['test_f1_macro']:.4f}")
print(f"Misclassified flowers: {metrics['test_errors']} of {metrics['test_rows']}\n")
print(classification_report(y_test, y_pred, digits=4))

# %%
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_xlabel("Predicted species")
ax.set_ylabel("Actual species")
ax.set_title(f"Confusion matrix - {best_name} (test set)")
fig.tight_layout()
save_figure(fig, "confusion_matrix.png")

# %% [markdown]
# ## 6. Which measurements matter?

# %%
perm = permutation_importance(
    final_pipe, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE, scoring="f1_macro"
)
importance = pd.DataFrame(
    {"feature": FEATURES, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std}
).sort_values("importance_mean", ascending=False)
importance.round(4)

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
imp = importance.sort_values("importance_mean")
ax.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"], color="#4c9f70")
ax.set_xlabel("Drop in macro F1 when the feature is shuffled")
ax.set_title("Permutation importance on the test set")
fig.tight_layout()
save_figure(fig, "feature_importance.png")

# %% [markdown]
# ## 7. Results summary
#
# The figures and numbers above are written to `outputs/`. A short summary of what the run
# measured:

# %%
summary = pd.DataFrame(
    {
        "metric": ["Selected model", "Test accuracy", "Test macro F1", "Misclassified test flowers"],
        "value": [best_name, f"{metrics['test_accuracy']:.2%}", f"{metrics['test_f1_macro']:.4f}",
                  f"{metrics['test_errors']} / {metrics['test_rows']}"],
    }
)
print(summary.to_string(index=False))

with open(OUT / "metrics.json", "w") as fh:
    json.dump(metrics, fh, indent=2)
print(f"\nSaved metrics to {OUT / 'metrics.json'}")
