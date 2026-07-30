# Fish Market Weight Regression

Exploratory data analysis and regression modeling on the [Fish Market dataset](https://raw.githubusercontent.com/Ankit152/Fish-Market/main/Fish.csv) — predicting fish weight from body measurements and species, and comparing four modeling approaches (linear, log-linearized non-linear, polynomial, decision tree).

## Overview

The dataset contains 159 samples of 7 fish species sold at market, with weight (g) and four body measurements (vertical length, diagonal length, cross length, height, width). The goal is to build a model that predicts `Weight` from these measurements and species, then apply it to a real logistics problem: estimating how much water is needed to transport a batch of live fish.

![Weight distribution](weight_histogram.png)

*Weight is right-skewed and clearly non-normal (confirmed by Shapiro-Wilk below), which is why a log transform helps later.*

![Pairwise relationships](pairplot.png)

*Pairplot of all numeric features — the length measures are almost collinear with each other, and all show a curved (non-linear) relationship with weight.*

## Contents

1. **Exploratory Data Analysis** — data types, missing/zero-value cleanup, histograms (Sturges' rule), Shapiro-Wilk normality tests, Kruskal-Wallis test for species groups, Pearson correlation heatmap
2. **Non-linear regression** — log-linearization of the power-law relationship `Weight = a · Width^b`
3. **Polynomial regression** (degree 3)
4. **Decision Tree regression**
5. **Applied business case** — computing the number of tanker trips needed to transport 100,000 roach fry
6. **Overfitting vs. underfitting demo** using decision tree depth

## Key findings

- Weight and body measurements are **not normally distributed** (Shapiro-Wilk, p < 0.05 for all features), and species has a statistically significant effect on weight (Kruskal-Wallis, p ≈ 3.6e-15).

![Weight by species](weight_by_species_boxplot.png)

*Weight varies strongly by species (`Parkki` and `Roach` were merged after a Mann-Whitney U test found no significant difference between them, p ≈ 0.89 — reducing multicollinearity from the species dummy variables).*

- All length/height/width features are highly correlated with `Weight` (Pearson r ≈ 0.72–0.92), with the diagonal-length measures closest to r ≈ 0.92.

![Correlation heatmap](correlation_heatmap.png)
- The **log-linearized power-law model** (`Weight ~ Width` in log-log space, plus species) clearly outperformed the other approaches on held-out data:

![Width vs Weight, raw scale](width_vs_weight_linear.png)

*Raw scale: curved, non-linear relationship.*

![log(Width) vs log(Weight)](log_width_vs_log_weight.png)

*Log-log scale: linearized, near-perfect fit.*

| Model | R² (train) | R² (test) | MSE (test) | Predicted weight, Roach, Width=3.3 |
|---|---|---|---|---|
| Linear regression | 0.892 | 0.812 | 34,962 | 108.0 g |
| **Non-linear (log-linearized)** | **0.982** | **0.974** | **17,873** | 124.0 g |
| Polynomial (degree 3) | 0.921 | 0.853 | 27,429 | 114.8 g |
| Decision tree | 0.946 | 0.895 | 19,589 | 118.6 g |

- This makes physical sense: a fish's weight scales roughly with the cube of a linear measurement (volume), so a power-law fit describes the data better than a plain linear one.
- The decision tree performed reasonably well without any feature transformation:

![Decision tree structure](decision_tree_vlz.png)

- It was also used to illustrate **overfitting** (deep tree, high variance, near-perfect train R² but poor test R²) versus **underfitting** (shallow tree, high bias) versus a well-fit intermediate depth:

![Overfitting](overfitting.png)

*Overfitting (max_depth=50): fits noise, R² train ≈ 1.00, R² test ≈ 0.76.*

![Underfitting](underfitting.png)

*Underfitting (max_depth=1): too simple, R² test ≈ 0.66.*

![Good fit](good_fitting.png)

*Good fit (max_depth=4): R² test ≈ 0.87.*
- **Applied result:** using the non-linear model's weight prediction for 100,000 roach fry (Width = 3.3 cm), transporting the batch by milk tanker (3 m³ capacity, no aeration) requires roughly **38 tanker trips** (or 38 tankers running simultaneously).

## Tech stack

`pandas` · `numpy` · `scipy` · `seaborn` · `matplotlib` · `statsmodels` · `scikit-learn`

## Repository structure

```
.
├── fish_regression.ipynb   # main analysis notebook
├── images/                 # plots exported from the notebook, used in this README
└── README.md
```

## Getting started

```bash
pip install pandas numpy scipy seaborn matplotlib statsmodels scikit-learn jupyter
jupyter notebook fish_regression.ipynb
```

The notebook pulls the dataset directly from GitHub at runtime, so no local data file is needed.
