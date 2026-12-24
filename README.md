# 🛍️ Customer Segmentation Project

Grouping customers into segments based on their **demographics** (age, gender, income) and **behaviour**
(spending score, purchases per year, favourite category) using **K-Means clustering** in Python (scikit-learn).

## 🎯 Objective
- Perform clustering using Python (scikit-learn)
- Analyse purchase patterns and customer preferences
- Visualise the segments and their key characteristics

## 📂 Dataset
`data/customers.csv` - 200 customers with 7 columns:
`CustomerID, Gender, Age, Annual_Income_k, Spending_Score, Purchases_Per_Year, Favourite_Category`

> ℹ️ No dataset came with the task, so I created a **sample dataset** in the same style as the popular *Mall Customers* dataset
> using `create_dataset.py`. You can replace `data/customers.csv` with any real dataset that has similar columns.

## 🪜 Steps I followed
1. **Load** the data with pandas
2. **Clean** it - fill 5 empty incomes with the median, check for duplicates
3. **Explore** it - summary statistics and histograms
4. **Scale** the numbers with `StandardScaler` so every column counts equally
5. **Choose K** with the **Elbow Method** → K = 5
6. **Run K-Means** (`KMeans(n_clusters=5)`)
7. **Name the segments** using their average income and spending score
8. **Analyse purchase patterns** - favourite product category of each segment
9. **Write insights and recommendations**
10. **Save** the results (CSV files + charts)

## 📊 Results
K-Means found **5 customer segments** (silhouette score = 0.48):

| Segment | Customers | Share | Avg age | Avg income (k) | Spending score | Purchases/year | Top category |
|---|---:|---:|---:|---:|---:|---:|---|
| **Premium Shoppers** | 41 | 20.5% | 33 | 88 | 80 | 29 | Fashion |
| **Careful High Earners** | 36 | 18.0% | 40 | 85 | 18 | 7 | Home |
| **Average Shoppers** | 40 | 20.0% | 44 | 54 | 49 | 14 | Groceries |
| **Young Trend Followers** | 44 | 22.0% | 24 | 28 | 76 | 26 | Fashion |
| **Budget Savers** | 39 | 19.5% | 44 | 26 | 18 | 5 | Groceries |

### 💡 Key insights
- **Premium Shoppers** - high income and high spending. Best customers; reward them with VIP offers.
- **Careful High Earners** - earn as much as Premium Shoppers but spend very little. Biggest chance to grow sales (home products, EMI offers).
- **Average Shoppers** - middle of everything. Use loyalty points to encourage more spending.
- **Young Trend Followers** - low income but buy very often, mostly Fashion and Beauty. Use flash sales and social media.
- **Budget Savers** - low income and low spending, mostly Groceries. Use discounts and value packs.

## 🖼️ Charts
| | |
|---|---|
| ![Segments](outputs/charts/03_segments_income_vs_spending.png) | ![Elbow](outputs/charts/02_elbow_method.png) |
| ![Sizes](outputs/charts/04_segment_sizes_and_averages.png) | ![Categories](outputs/charts/05_category_preference.png) |

## ▶️ How to run
```bash
git clone https://github.com/Roshan-2007/customer-segmentation-project.git
cd customer-segmentation-project
pip install -r requirements.txt
jupyter notebook customer_segmentation.ipynb      # run all cells
# or run the script:
python customer_segmentation.py
```

## 🗂️ Files
```
├── README.md
├── requirements.txt
├── create_dataset.py              # makes data/customers.csv
├── customer_segmentation.ipynb    # main notebook (already run, outputs visible)
├── customer_segmentation.py       # same code as a script
├── data/customers.csv
└── outputs/
    ├── customers_segmented.csv    # every customer with their segment
    ├── segment_summary.csv        # one row per segment
    └── charts/                    # 5 PNG charts
```

## 📚 Simple concept guide
- **Clustering** - automatically grouping similar items together (no labels needed).
- **K-Means** - picks K centre points, puts each customer into the nearest centre, moves the centres to the middle of their group, and repeats until nothing changes.
- **Scaling** - making all columns use a similar range, because K-Means is based on distance.
- **Elbow Method** - plot the error for K = 1..10 and pick K where the line bends.
- **Inertia** - the total distance between customers and their group centre (lower = tighter groups).
- **Silhouette score** - how well separated the groups are (closer to 1 is better).

## ❓ Questions you may be asked
1. **Why K-Means?** It is simple, fast and works well for numeric customer data.
2. **Why did you scale the data?** Income is a bigger number than age; without scaling it would dominate the distance.
3. **How did you pick K = 5?** The Elbow Method line bends at 5, and 5 segments are easy for a business to use.
4. **How did you name the segments?** I looked at each cluster's average income and spending score.
5. **What would you improve?** Use a real company dataset, add more behaviour columns, and try other methods (DBSCAN, hierarchical clustering).

## 👤 Author
**Roshan Sheriff U** - B.E. EEE, VSB College of Engineering Technical Campus, Coimbatore
[GitHub](https://github.com/Roshan-2007) · [LinkedIn](https://linkedin.com/in/roshan-sheriff-900566421)
