# %% [markdown]
# # Customer Segmentation Project (Beginner Version)
#
# **What is customer segmentation?**
# Dividing customers into groups that behave in a similar way, so a shop can treat each group differently
# (different offers, different messages).
#
# **How we do it:** we use **K-Means clustering**. It looks at the numbers (age, income, spending...) and
# automatically puts similar customers into the same group.
#
# **Steps in this notebook**
# 1. Load the data
# 2. Clean the data
# 3. Look at the data (simple charts)
# 4. Prepare the data (scaling)
# 5. Find the best number of groups (elbow method)
# 6. Run K-Means
# 7. Understand and name the groups
# 8. Purchase patterns and preferences
# 9. Insights and recommendations
# 10. Save the results

# %% [markdown]
# ## Step 1: Import libraries and load the data

# %%
import pandas as pd                      # tables and data handling
import matplotlib.pyplot as plt          # charts
import seaborn as sns                    # nicer charts
from sklearn.preprocessing import StandardScaler   # puts all numbers on the same scale
from sklearn.cluster import KMeans                 # the clustering algorithm
from sklearn.metrics import silhouette_score       # a score to check how good the groups are
from IPython.display import display                # shows tables nicely

sns.set_theme(style="whitegrid")

df = pd.read_csv("data/customers.csv")
print("Rows and columns:", df.shape)
display(df.head())

# %% [markdown]
# **Columns:** `Gender`, `Age`, `Annual_Income_k` (income in thousands), `Spending_Score` (1-100, higher = spends more),
# `Purchases_Per_Year`, `Favourite_Category`.

# %% [markdown]
# ## Step 2: Clean the data
# Check for empty cells (missing values) and duplicate rows.

# %%
print("Missing values in each column:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# %% [markdown]
# A few incomes are empty. We fill them with the **median** (the middle value) so we do not lose those customers.

# %%
df["Annual_Income_k"] = df["Annual_Income_k"].fillna(df["Annual_Income_k"].median())
print("Missing values left:", df.isnull().sum().sum())

# %% [markdown]
# ## Step 3: Look at the data

# %%
display(df.describe().round(1))

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, column in zip(axes, ["Age", "Annual_Income_k", "Spending_Score"]):
    sns.histplot(df[column], bins=15, kde=True, ax=ax, color="steelblue")
    ax.set_title(column)
plt.suptitle("How are the customers spread out?", y=1.03)
plt.tight_layout()
plt.savefig("outputs/charts/01_data_overview.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Step 4: Prepare the data (scaling)
# K-Means measures distances between customers. Income (like 88) is a much bigger number than Age (like 33),
# so income would dominate. **Scaling** puts every column on the same scale so each one counts equally.
#
# We cluster on these 4 columns:

# %%
features = ["Age", "Annual_Income_k", "Spending_Score", "Purchases_Per_Year"]
X = StandardScaler().fit_transform(df[features])
print("Scaled data shape:", X.shape)

# %% [markdown]
# ## Step 5: How many groups (K)? - the Elbow Method
# We try K = 1 to 10. For each K, K-Means gives an error score called **inertia** (lower = tighter groups).
# More groups always lower the error, but at some point the improvement becomes small.
# That bend in the line (the "elbow") is a good choice for K.

# %%
inertia = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(X)
    inertia.append(model.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(range(1, 11), inertia, marker="o", color="steelblue")
plt.axvline(5, color="red", linestyle="--", label="chosen K = 5")
plt.xlabel("Number of groups (K)")
plt.ylabel("Inertia (error)")
plt.title("Elbow Method")
plt.legend()
plt.savefig("outputs/charts/02_elbow_method.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# The line bends at **K = 5**, so we use 5 groups.

# %% [markdown]
# ## Step 6: Run K-Means with K = 5

# %%
kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)          # each customer gets a cluster number 0-4

print("Customers in each cluster:")
print(df["Cluster"].value_counts().sort_index())
print("\nSilhouette score:", round(silhouette_score(X, df["Cluster"]), 2),
      "(between -1 and 1, closer to 1 = clearly separated groups)")

# %% [markdown]
# ## Step 7: Understand and name the groups
# Average values of each cluster tell us what kind of customers it contains.

# %%
cluster_averages = df.groupby("Cluster")[["Age", "Annual_Income_k", "Spending_Score", "Purchases_Per_Year"]].mean().round(1)
display(cluster_averages)


# %% [markdown]
# Now we give each cluster a simple business name using its average income and spending score.

# %%
def name_group(row):
    income = row["Annual_Income_k"]
    score = row["Spending_Score"]
    if income >= 70 and score >= 60:
        return "Premium Shoppers"          # high income, high spending
    elif income >= 70:
        return "Careful High Earners"     # high income, low spending
    elif income < 45 and score >= 60:
        return "Young Trend Followers"    # low income, high spending
    elif income < 45:
        return "Budget Savers"            # low income, low spending
    else:
        return "Average Shoppers"         # middle income, middle spending


names = cluster_averages.apply(name_group, axis=1)
df["Segment"] = df["Cluster"].map(names)
print(names)

ORDER = ["Premium Shoppers", "Careful High Earners", "Average Shoppers", "Young Trend Followers", "Budget Savers"]
PALETTE = dict(zip(ORDER, sns.color_palette("Set2", 5)))

# %% [markdown]
# ### The main chart: Income vs Spending Score

# %%
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="Annual_Income_k", y="Spending_Score", hue="Segment",
                hue_order=ORDER, palette=PALETTE, s=70)
plt.title("Customer Segments: Income vs Spending Score")
plt.xlabel("Annual income (thousands)")
plt.ylabel("Spending score (1-100)")
plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.savefig("outputs/charts/03_segments_income_vs_spending.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Segment summary table

# %%
summary = df.groupby("Segment").agg(
    Customers=("CustomerID", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Income_k=("Annual_Income_k", "mean"),
    Avg_Spending_Score=("Spending_Score", "mean"),
    Avg_Purchases_Per_Year=("Purchases_Per_Year", "mean"),
    Top_Category=("Favourite_Category", lambda x: x.mode()[0]),   # most common category
).round(1).loc[ORDER]
summary["Share_of_Customers_%"] = (summary["Customers"] / len(df) * 100).round(1)
display(summary)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

summary["Customers"].plot(kind="barh", ax=axes[0], color=[PALETTE[s] for s in ORDER])
axes[0].invert_yaxis()
axes[0].set_title("Number of customers in each segment")
axes[0].set_ylabel("")

summary[["Avg_Income_k", "Avg_Spending_Score", "Avg_Purchases_Per_Year"]].plot(kind="bar", ax=axes[1])
axes[1].set_title("Average income, spending score and purchases")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.savefig("outputs/charts/04_segment_sizes_and_averages.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Step 8: Purchase patterns and customer preferences
# Which product category does each segment like most? (percentage of customers in each segment)

# %%
category_mix = pd.crosstab(df["Segment"], df["Favourite_Category"], normalize="index").mul(100).round(0).loc[ORDER]
display(category_mix)

plt.figure(figsize=(9, 5))
sns.heatmap(category_mix, annot=True, fmt=".0f", cmap="Blues")
plt.title("Favourite category by segment (%)")
plt.xlabel("")
plt.ylabel("")
plt.savefig("outputs/charts/05_category_preference.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Step 9: Key insights and recommendations

# %% [markdown]
# ## Step 9: Key insights and recommendations
#
# | Segment | Who they are | What they like | What the shop should do |
# |---|---|---|---|
# | **Premium Shoppers** (20.5%) | High income (~87k), very high spending, ~29 purchases/year | Fashion, Electronics | Reward them: VIP offers, early access to new launches |
# | **Careful High Earners** (18.0%) | High income (~85k) but low spending, only ~7 purchases/year | Home (53%) | Biggest opportunity: home-product offers, trust builders (reviews, warranty), easy EMI |
# | **Average Shoppers** (20.0%) | Middle income, middle spending | A mix of everything | Loyalty points and small nudges to increase spending |
# | **Young Trend Followers** (22.0%) | Young (~25), low income (~29k) but high spending, ~26 purchases/year | Fashion and Beauty | Flash sales, social-media ads, student discounts, referral rewards |
# | **Budget Savers** (19.5%) | Low income, low spending, ~5 purchases/year | Groceries (64%) | Value packs, discount coupons, essentials bundles |
#
# **Main findings**
# - Income alone does not decide spending: *Careful High Earners* earn as much as *Premium Shoppers* but spend far less.
# - *Young Trend Followers* earn little but buy very often, which makes them a loyal and active group.
# - Each segment prefers different product categories, so one common offer for everyone would not work well.
# - Targeted marketing (a different message for each segment) is more effective than one message for all customers.

# %% [markdown]
# ## Step 10: Save the results

# %%
df.drop(columns=["Cluster"]).to_csv("outputs/customers_segmented.csv", index=False)
summary.to_csv("outputs/segment_summary.csv")
print("Saved: outputs/customers_segmented.csv and outputs/segment_summary.csv")
print("Charts saved in: outputs/charts/")
