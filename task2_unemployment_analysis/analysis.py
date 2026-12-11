# %% [markdown]
# # Unemployment Analysis with Python
#
# CodeAlpha Data Science internship, Task 2.
#
# **Goal:** clean and explore India's monthly unemployment figures, describe the trends, and
# measure what the Covid-19 lockdown did to unemployment.
#
# **Data:** `data/Unemployment_in_India.csv`, monthly estimates of the unemployment rate,
# the number of employed people and the labour participation rate for 28 Indian states and
# union territories, split into rural and urban areas, May 2019 to June 2020.
#
# **Definitions used here**
# - *Unemployment rate*: share of the labour force without work.
# - *Labour participation rate*: share of the population that is working or looking for work.
# - *Pre-Covid period*: May 2019 to February 2020.
# - *Lockdown period*: March to June 2020. India's national lockdown began on 24 March 2020.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_PATH = ROOT / "Unemployment_in_India.csv"
OUT = ROOT  # figures and result files are written next to the script

IN_NOTEBOOK = "__file__" not in globals()


def save_figure(fig, name: str) -> None:
    """Write a figure into outputs/, and free it when this runs as a plain script."""
    fig.savefig(OUT / name, bbox_inches="tight")
    if not IN_NOTEBOOK:
        plt.close(fig)


sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120
pd.set_option("display.width", 130)

RATE = "Estimated Unemployment Rate (%)"
EMPLOYED = "Estimated Employed"
LPR = "Estimated Labour Participation Rate (%)"
COVID_START = pd.Timestamp("2020-03-01")

# %% [markdown]
# ## 1. Load and clean
#
# The raw file needs four fixes: column names carry stray spaces, dates are day-first strings,
# the file ends with blank rows, and the area label is missing on some rows.

# %%
raw = pd.read_csv(DATA_PATH)
print(f"Raw shape: {raw.shape}")
print(f"Completely blank rows: {raw.isna().all(axis=1).sum()}")

df = raw.copy()
df.columns = [c.strip() for c in df.columns]
df["Region"] = df["Region"].astype("string").str.strip()
df = df.dropna(how="all")
df["Date"] = pd.to_datetime(df["Date"].astype("string").str.strip(), format="%d-%m-%Y")
df = df.sort_values(["Date", "Region", "Area"]).reset_index(drop=True)

print(f"Clean shape: {df.shape}")
print(f"Date range: {df['Date'].min():%b %Y} to {df['Date'].max():%b %Y}")
print(f"Regions: {df['Region'].nunique()}  |  Months: {df['Date'].nunique()}")
print("\nMissing values per column after cleaning:")
print(df.isna().sum().to_string())
print("\nRows with a missing area label:")
print(df[df["Area"].isna()][["Region", "Date", "Area"]].to_string(index=False))

# %% [markdown]
# The blank rows are gone. Every remaining row has a rate, an employed count and a
# participation rate. A small number of rows have no rural/urban label, so those rows stay in
# the national totals but are left out of any rural-versus-urban comparison.

# %%
df[["Region", "Date", "Area", RATE, EMPLOYED, LPR]].head(6)

# %%
df[[RATE, EMPLOYED, LPR]].describe().round(2)

# %% [markdown]
# ## 2. National trend

# %%
monthly = (
    df.groupby(df["Date"].dt.to_period("M"))
    .agg(mean_rate=(RATE, "mean"), mean_lpr=(LPR, "mean"), employed=(EMPLOYED, "sum"), rows=(RATE, "size"))
    .reset_index()
)
monthly["month"] = monthly["Date"].dt.to_timestamp()
monthly[["month", "mean_rate", "mean_lpr", "employed"]].round(2)

# %%
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(monthly["month"], monthly["mean_rate"], marker="o", lw=2.2, color="#b5446e")
ax.axvspan(COVID_START, monthly["month"].max() + pd.Timedelta(days=20), color="#f2c4ce", alpha=0.45,
           label="Covid lockdown period")
ax.set_ylabel("Mean unemployment rate (%)")
ax.set_title("Average unemployment rate across Indian states, May 2019 - June 2020")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.legend(loc="upper left")
ax.set_xlim(monthly["month"].min() - pd.Timedelta(days=15), monthly["month"].max() + pd.Timedelta(days=20))
ax.annotate(f"Peak {monthly.loc[monthly['mean_rate'].idxmax(), 'mean_rate']:.1f}%",
            xy=(monthly.loc[monthly['mean_rate'].idxmax(), "month"],
                monthly.loc[monthly['mean_rate'].idxmax(), "mean_rate"]),
            xytext=(-110, -28), textcoords="offset points", fontsize=9,
            arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
fig.tight_layout()
save_figure(fig, "unemployment_trend.png")

# %%
fig, ax = plt.subplots(figsize=(11, 4.4))
ax.plot(monthly["month"], monthly["employed"] / 1e6, marker="o", lw=2.2, color="#2f6f8f")
ax.axvspan(COVID_START, monthly["month"].max() + pd.Timedelta(days=20), color="#cfe3ee", alpha=0.6)
ax.set_ylabel("Employed people (millions, sum of state estimates)")
ax.set_title("Total estimated employed, all reporting states")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.set_xlim(monthly["month"].min() - pd.Timedelta(days=15), monthly["month"].max() + pd.Timedelta(days=20))
fig.tight_layout()
save_figure(fig, "employed_trend.png")

# %% [markdown]
# ## 3. Rural versus urban

# %%
by_area = (
    df.dropna(subset=["Area"])
    .groupby([df["Date"].dt.to_period("M"), "Area"])[RATE]
    .mean()
    .unstack()
)
by_area.index = by_area.index.to_timestamp()
by_area.round(2)

# %%
fig, ax = plt.subplots(figsize=(11, 4.6))
for col, color in [("Rural", "#4c9f70"), ("Urban", "#c46a2b")]:
    ax.plot(by_area.index, by_area[col], marker="o", lw=2.2, color=color, label=col)
ax.axvspan(COVID_START, by_area.index.max() + pd.Timedelta(days=20), color="#eeeeee", alpha=0.8,
           label="Lockdown period")
ax.set_ylabel("Mean unemployment rate (%)")
ax.set_title("Rural and urban unemployment rates")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.legend()
ax.set_xlim(by_area.index.min() - pd.Timedelta(days=15), by_area.index.max() + pd.Timedelta(days=20))
fig.tight_layout()
save_figure(fig, "rural_vs_urban.png")

# %% [markdown]
# ## 4. States and union territories

# %%
state = df.groupby("Region")[RATE].agg(["mean", "median", "max"]).sort_values("mean", ascending=False)
state.round(2)

# %%
top10 = state.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.barh(top10.index, top10["mean"], color="#8a5fb0")
ax.set_xlabel("Mean unemployment rate (%), May 2019 - June 2020")
ax.set_title("Ten highest-unemployment regions")
for i, v in enumerate(top10["mean"]):
    ax.text(v + 0.4, i, f"{v:.1f}", va="center", fontsize=9)
fig.tight_layout()
save_figure(fig, "state_ranking.png")

# %% [markdown]
# ## 5. The Covid-19 effect
#
# Same regions, two windows: before the lockdown and during it.

# %%
PRE = "Pre-Covid (May 2019 - Feb 2020)"
LOCK = "Lockdown (Mar - Jun 2020)"
df["period"] = pd.Categorical(
    np.where(df["Date"] < COVID_START, PRE, LOCK), categories=[PRE, LOCK], ordered=True
)

# Monthly totals first, so the two windows are compared on a per-month basis even though
# they contain different numbers of months.
monthly_emp = df.groupby(df["Date"].dt.to_period("M"))[EMPLOYED].sum()
covid = (
    df.groupby("period", observed=True)
    .agg(mean_rate=(RATE, "mean"), mean_lpr=(LPR, "mean"), rows=(RATE, "size"))
)
covid["mean_employed_millions"] = [
    float(monthly_emp[monthly_emp.index.isin(df.loc[df["period"] == p_, "Date"].dt.to_period("M").unique())].mean() / 1e6)
    for p_ in covid.index
]
covid.round(2)

# %%
overall = df.groupby("period", observed=True)[RATE].mean().reindex([PRE, LOCK])
change = overall[LOCK] - overall[PRE]
change_pct = change / overall[PRE] * 100
print(f"Mean unemployment rate, pre-Covid: {overall[PRE]:.2f}%")
print(f"Mean unemployment rate, lockdown: {overall[LOCK]:.2f}%")
print(f"Change: +{change:.2f} percentage points (+{change_pct:.1f}%)")

# %%
area_period = (
    df.dropna(subset=["Area"])
    .groupby(["period", "Area"], observed=True)[RATE]
    .mean()
    .unstack()
    .reindex([PRE, LOCK])
)
fig, ax = plt.subplots(figsize=(8, 4.4))
x = np.arange(len(area_period.columns) + 1)
width = 0.36
pre = [area_period.loc[PRE, "Rural"], area_period.loc[PRE, "Urban"], overall[PRE]]
post = [area_period.loc[LOCK, "Rural"], area_period.loc[LOCK, "Urban"], overall[LOCK]]
ax.bar(x - width / 2, pre, width, label="Pre-Covid", color="#8fb8d8")
ax.bar(x + width / 2, post, width, label="Lockdown", color="#c0504d")
ax.set_xticks(x)
ax.set_xticklabels(["Rural", "Urban", "All areas"])
ax.set_ylabel("Mean unemployment rate (%)")
ax.set_title("Unemployment before and during the Covid-19 lockdown")
ax.legend()
for xi, (a, b) in enumerate(zip(pre, post)):
    ax.text(xi - width / 2, a + 0.3, f"{a:.1f}", ha="center", fontsize=9)
    ax.text(xi + width / 2, b + 0.3, f"{b:.1f}", ha="center", fontsize=9)
fig.tight_layout()
save_figure(fig, "covid_comparison.png")
print(area_period.round(2))

# %% [markdown]
# ### Which regions were hit hardest?

# %%
pivot = df.pivot_table(index="Region", columns="period", values=RATE, aggfunc="mean")
pivot = pivot[[PRE, LOCK]]
pivot["change_pp"] = pivot[LOCK] - pivot[PRE]
pivot = pivot.sort_values("change_pp", ascending=False)
pivot.round(2).head(10)

# %%
worst = pivot.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.barh(worst.index, worst["change_pp"], color="#c0504d")
ax.set_xlabel("Rise in mean unemployment rate (percentage points)")
ax.set_title("Largest lockdown increases, by region")
for i, v in enumerate(worst["change_pp"]):
    ax.text(v + 0.3, i, f"+{v:.1f}", va="center", fontsize=9)
fig.tight_layout()
save_figure(fig, "state_covid_change.png")

# %% [markdown]
# ### Labour participation and the unemployment rate

# %%
fig, ax = plt.subplots(figsize=(7.5, 5))
sns.scatterplot(data=df, x=LPR, y=RATE, hue="period", alpha=0.65, ax=ax, palette=["#4c9f70", "#c0504d"])
ax.set_xlabel("Labour participation rate (%)")
ax.set_ylabel("Unemployment rate (%)")
ax.set_title("Labour participation against unemployment, every region-month")
fig.tight_layout()
save_figure(fig, "participation_vs_rate.png")
print(df[[RATE, LPR, EMPLOYED]].corr().round(3))

# %% [markdown]
# ## 6. What the data shows
#
# The numbers above support these observations. They are descriptive: the file is a set of
# state-level estimates, not a controlled experiment, so they describe what happened rather
# than prove a cause.

# %%
insights = {
    "rows_raw": int(raw.shape[0]),
    "rows_clean": int(df.shape[0]),
    "blank_rows_dropped": int(raw.isna().all(axis=1).sum()),
    "regions": int(df["Region"].nunique()),
    "months": int(df["Date"].nunique()),
    "date_min": f"{df['Date'].min():%Y-%m}",
    "date_max": f"{df['Date'].max():%Y-%m}",
    "pre_covid_mean_rate": round(float(overall[PRE]), 2),
    "lockdown_mean_rate": round(float(overall[LOCK]), 2),
    "change_pp": round(float(change), 2),
    "change_pct": round(float(change_pct), 1),
    "peak_month": f"{monthly.loc[monthly['mean_rate'].idxmax(), 'month']:%Y-%m}",
    "peak_rate": round(float(monthly["mean_rate"].max()), 2),
    "pre_covid_employed_millions": round(float(covid.loc[PRE, "mean_employed_millions"]), 1),
    "lockdown_employed_millions": round(float(covid.loc[LOCK, "mean_employed_millions"]), 1),
    "highest_state": state.index[0],
    "highest_state_mean": round(float(state["mean"].iloc[0]), 2),
    "largest_increase_state": pivot.index[0],
    "largest_increase_pp": round(float(pivot["change_pp"].iloc[0]), 2),
    "rural_pre": round(float(area_period.loc[PRE, "Rural"]), 2),
    "rural_lockdown": round(float(area_period.loc[LOCK, "Rural"]), 2),
    "urban_pre": round(float(area_period.loc[PRE, "Urban"]), 2),
    "urban_lockdown": round(float(area_period.loc[LOCK, "Urban"]), 2),
}
print(json.dumps(insights, indent=2))
with open(OUT / "insights.json", "w") as fh:
    json.dump(insights, fh, indent=2)
print(f"\nSaved to {OUT / 'insights.json'}")
