# Unemployment Analysis with Python

CodeAlpha Data Science Internship — Task 2

Mariam Ibrahim · Student ID CA/DF1/438128

## What this project does

Cleans and explores India's monthly unemployment figures, describes the trend across states,
and measures what the Covid-19 lockdown did to unemployment, employment and labour
participation.

## Dataset

`Unemployment_in_India.csv` — monthly estimates from May 2019 to June 2020 for 28 Indian
states and union territories, each split into rural and urban areas: unemployment rate,
number of employed people, and labour participation rate.

Source: the Kaggle dataset linked in the task,
https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india (file 1,
`Unemployment in India.csv`).

The raw file has 768 rows; 28 of them are completely blank and are dropped, leaving 740
region-month rows.

Periods used in the comparison:

- **Pre-Covid:** May 2019 to February 2020 (10 months)
- **Lockdown:** March to June 2020 (4 months). India's national lockdown began on 24 March 2020.

## Results

| Measure | Pre-Covid | Lockdown | Change |
|---|---:|---:|---:|
| Mean unemployment rate, all areas | 9.51% | 17.77% | +8.26 points (+86.9%) |
| Mean unemployment rate, rural | 8.09% | 16.18% | +8.09 points |
| Mean unemployment rate, urban | 10.84% | 19.28% | +8.44 points |
| Employed people per month (all states) | 400.2 million | 332.4 million | −67.8 million |

Peak month: **May 2020, 24.88%** average unemployment across the reporting states, up from
9.51% before the pandemic.

Regions with the largest lockdown increase in the unemployment rate:

| Region | Pre-Covid | Lockdown | Change |
|---|---:|---:|---:|
| Puducherry | 1.59% | 38.96% | +37.4 points |
| Tamil Nadu | 2.84% | 25.40% | +22.6 points |
| Jharkhand | 14.28% | 36.35% | +22.1 points |
| Bihar | 13.83% | 31.63% | +17.8 points |
| Karnataka | 3.23% | 15.28% | +12.0 points |

The highest average unemployment across the whole period is Tripura (28.35%), then Haryana
(26.28%), Jharkhand (20.58%) and Bihar (18.92%).

## What the data shows

- **The shock is large and short.** Unemployment roughly doubled in two months and had started
  falling by June 2020, but it was still above the pre-Covid level when the data ends.
- **Urban areas were hit harder in absolute terms** (10.84% to 19.28%) even though rural areas
  saw a similar proportional jump. The urban rate stays above the rural rate in every month of
  the file.
- **Employment collapsed by about 68 million jobs** between the pre-Covid months and the
  lockdown months, measured as the monthly total of the state estimates.
- **The effect is uneven across regions.** A few states absorbed almost all of the increase
  (Puducherry, Tamil Nadu, Jharkhand), while others barely moved, so a national average hides
  a very wide spread.
- **Labour participation barely moved** in this file (correlation with the unemployment rate is
  about 0.003), which means the rise in unemployment shows up as people losing work rather
  than as people leaving the labour force in the recorded estimates.

These are descriptive statistics from a set of state-level estimates, not a controlled
experiment. They show what happened in the recorded period; they do not by themselves prove
that the lockdown caused each regional difference.

## Files

```
├── analysis.py                      # the whole analysis, runnable top to bottom
├── unemployment_analysis.ipynb      # same code as a notebook, with all outputs and plots
├── Unemployment_in_India.csv        # dataset
├── unemployment_trend.png           # national trend with the lockdown shaded
├── employed_trend.png               # monthly employed totals
├── rural_vs_urban.png               # the two areas over time
├── state_ranking.png                # highest-unemployment regions
├── covid_comparison.png             # before vs during, by area
├── state_covid_change.png           # largest regional increases
├── participation_vs_rate.png        # labour participation against unemployment
├── insights.json                    # every number quoted above
├── requirements.txt
└── README.md
```

Running `analysis.py` rewrites the figures and `insights.json` in this folder.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
```

All figures and `outputs/insights.json` are regenerated from the CSV. No internet access and no
credentials are needed.

## Libraries

pandas, NumPy, Matplotlib, seaborn.
