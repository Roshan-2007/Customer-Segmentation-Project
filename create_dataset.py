"""
Creates data/customers.csv  (200 customers).

The task did not come with a dataset, so this file makes one that looks like the
popular "Mall Customers" dataset (Age, Income, Spending Score) plus two extra
columns about shopping behaviour. Running it again gives the same data (seed = 42).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
CATEGORIES = ["Fashion", "Electronics", "Home", "Groceries", "Beauty"]

# count, age (mean, std), income (mean, std), spending score, purchases per year, category chances
groups = [
    (40, (33, 5), (88, 10), (82, 8), (30, 5), [0.30, 0.35, 0.20, 0.05, 0.10]),  # rich + big spenders
    (35, (41, 6), (87, 10), (18, 8), (6, 2),  [0.10, 0.30, 0.40, 0.15, 0.05]),  # rich + low spending
    (45, (43, 9), (55, 8),  (50, 7), (14, 3), [0.20, 0.20, 0.20, 0.25, 0.15]),  # middle of everything
    (40, (25, 4), (26, 8),  (78, 8), (28, 5), [0.40, 0.15, 0.05, 0.05, 0.35]),  # young, low income, high spending
    (40, (45, 9), (26, 8),  (20, 8), (5, 2),  [0.05, 0.05, 0.25, 0.60, 0.05]),  # low income + low spending
]

parts = []
for n, age, income, score, purchases, cat_p in groups:
    parts.append(pd.DataFrame({
        "Age": rng.normal(*age, n),
        "Annual_Income_k": rng.normal(*income, n),
        "Spending_Score": rng.normal(*score, n),
        "Purchases_Per_Year": rng.normal(*purchases, n),
        "Favourite_Category": rng.choice(CATEGORIES, n, p=cat_p),
    }))

df = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
df["Age"] = df["Age"].clip(18, 70).round().astype(int)
df["Annual_Income_k"] = df["Annual_Income_k"].clip(15, 140).round().astype(int)
df["Spending_Score"] = df["Spending_Score"].clip(1, 100).round().astype(int)
df["Purchases_Per_Year"] = df["Purchases_Per_Year"].clip(1, 50).round().astype(int)
df["Gender"] = rng.choice(["Male", "Female"], len(df))
df.insert(0, "CustomerID", range(1, len(df) + 1))

# leave a few incomes empty so we can practise cleaning
df.loc[rng.choice(df.index, 5, replace=False), "Annual_Income_k"] = np.nan

df = df[["CustomerID", "Gender", "Age", "Annual_Income_k", "Spending_Score",
         "Purchases_Per_Year", "Favourite_Category"]]
df.to_csv("data/customers.csv", index=False)
print(df.head())
print(df.shape)
