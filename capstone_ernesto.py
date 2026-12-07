# ISM 2411 Capstone - Retail Store Sales
# Author: Ernesto Espinosa
# Date: 12/6/2026

# Business Questions:
 # 1. Which product categories contribute the most to overall sales revenue?
 # 2. Which months produce the highest revenue, and how do they compare to with the average monthly revenue?
 # 3. Which region generates the most revenue, and how does the sales volume(units sold) compare to other regions?

# AI Disclosure: I used ChatGPT for code debugging, understanding code, guidance, understanding data analysis.
# I also used it to give a a variety of example questions to help me create mine, and to help me organize the project.
# I asked it to help me and break steps down for me while ensuring I did the work.  


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_retail.csv"   # my dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print("Duplicate rows:", df.duplicated().sum())


print(df["Product Category"].value_counts())
print(df["Region"].value_counts())
print(df["Unit Price"].head(10))

# Inspect unsual date formats and invalid dates
parsed_dates = pd.to_datetime(df["Order Date"], format="mixed", errors="coerce") 

print("Invalid non-blank dates:")
print(df.loc[parsed_dates.isna() & df["Order Date"].notna(), "Order Date"].value_counts())

print("Dates containing slashes:")
print(df[df["Order Date"].str.contains("/", na=False)]["Order Date"].head(10))

# Inspect negative prices that represent returns
print("Negative prices:")
print(df["Unit Price"].str.startswith("-", na=False).sum())

# Inspect unusual quantities
print("Quantities equal to 9999:", (df["Quantity Sold"] == 9999).sum())
print("Quantities equal to zero:", (df["Quantity Sold"] == 0).sum())

# Data Quality Observations:
# 1. The raw data contains 5000 rows and 6 columns.
# 2. The order data is stored as a string.
# 3. Column names show capital letters and spaces.
# 4. Order Date is missing 17 values and has 24 invalid dates.
# 5. Dates are in inconsistent formats.
# 6. There are 148 negative prices.
# 7. Region has 134 missing values.
# 8. Quality Sold has 107 missing values.
# 9. There are 3 impossible quantities of 9999.
# 10. There are 24 suspsious quantities of zero.
# 11. There are 40 duplicate rows.




# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
# The reason we standardize column names and print is because consistant column names makes the names easier to read and work with.
df.columns = df.columns.str.lower().str.replace(" ", "_")

print("Updated column names:", df.columns.tolist())


# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without an order date
df = df.dropna(subset=["order_date"])

# Parse order_date — coerce bad dates to NaT
# Reason: The dataset contains mixed data formats and is unclear.
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")

# Dropping Invalid Dates after parsing
# Reason: The invalid dates are not being used for time based intervals.
df = df.dropna(subset=["order_date"])


print("Shape after cleaning dates:", df.shape)
print("Remaining missing dates:", df["order_date"].isnull().sum())




# Fix unit_price: strip "$" and ",", convert to float
# Reason: The prices need to be numeric so we can calculate revenue.
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

print(df["unit_price"].head(10))
print("Unit price data type:", df["unit_price"].dtype)



# Exclude returns (negative unit_price)
# Reason: The analysis focuses on the sales not the returned products.
df = df[df["unit_price"] >= 0]

print("Shape after removing returns:", df.shape)
print("Remaining negative prices:", (df["unit_price"] < 0).sum())



# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["quantity_sold"] != 9999]

# Remove quantities of zero
# Reason: The orders with zero units do not contribute anything to the sales.
df = df[df["quantity_sold"] != 0]


print("Shape after removing impossible quantities:", df.shape)
print("Remaining quantities of 9999:", (df["quantity_sold"] == 9999).sum())
print("Remaining quantities of zero:", (df["quantity_sold"] == 0).sum())

print("Missing quantities before filling:", df["quantity_sold"].isnull().sum())
print("Median quantity:", df["quantity_sold"].median())

# Fill missing quantity_sold with median (low %, aggregate impact minimal)
# Reason: The median shows a typical quantity without dropping rows.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

print("Remaining missing quantities:", df["quantity_sold"].isnull().sum())
print("Shape after filling missing quantities:", df.shape)

print("Missing regions before filling:", df["region"].isnull().sum())

# Fill missing regions in with unknown
# Reason: In order to preserve sales records without having to add a wrong region.
df["region"] = df["region"].fillna("Unknown")

print("Remaining missing regions:", df["region"].isnull().sum())
print(df["region"].value_counts())


# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
# Reason: Consistant category names allows for accurate grouping and revenue totals. It also makes them understandable.
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

print("Cleaned product categories:")
print(df["product_category"].value_counts())
print("Number of product categories:", df["product_category"].nunique())

print("Duplicates before removal:", df.duplicated().sum())

# Remove duplicates
# Reason: Duplicate records may cause sales and revenue totals to increase. 
df = df.drop_duplicates()

print("Remaining duplicates:", df.duplicated().sum())
print("Clean shape:", df.shape)

print("Remaining missing values:")
print(df.isnull().sum())

df.info()

 
# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

print("Derived columns:")
print(df[["revenue", "month", "quarter"]].head())

print("Shape after adding derived columns:", df.shape)


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))



# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which product categories contribute the most to overall sales revenue?
# Analysis code
category_revenue = df.groupby("product_category")["revenue"].sum().reset_index()
category_revenue = category_revenue.sort_values("revenue", ascending=False)

category_revenue["percentage"] = category_revenue["revenue"] / df["revenue"].sum() * 100

print("\nBusiness Question 1:")
print(category_revenue)

# Chart code
plt.figure(figsize=(10, 6))
plt.bar(category_revenue["product_category"], category_revenue["revenue"], color="steelblue")
plt.title("Total Sales Revenue by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_category.png", dpi=150, bbox_inches="tight")
plt.show()


# A fidning was that electronics generated the most revenue at $830,518.13,
# and accounted for about 40% of total revenue sales revenue, and
# with furniture coming in at 17.06%. 



# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which months produce the highest revenue, and how do they compare to with the average monthly revenue?
# [Analysis + chart]
monthly_revenue = df.groupby("month")["revenue"].sum().reset_index()


average_monthly_revenue = monthly_revenue["revenue"].mean()

monthly_revenue["percent_difference"] = (monthly_revenue["revenue"] - average_monthly_revenue) / average_monthly_revenue * 100

print("\nBusiness Question 2:")
print(monthly_revenue)
print("Average monthly revenue:", round(average_monthly_revenue, 2))


# Chart
plt.figure(figsize=(10, 6))
plt.plot(monthly_revenue["month"], monthly_revenue["revenue"], marker="o", color="steelblue")
plt.axhline(average_monthly_revenue, color="red", linestyle="--", label="Average Monthly Revenue")
plt.title("Monthly Sales Revenue in 2025")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout
plt.savefig("charts/q2_monthly_revenue.png", dpi=150, bbox_inches="tight")
plt.show()


# A finding was that the month of December generated the highest revenue at $216,243.15,
# which comes in at 28.01%, which is also above the monthly average of $168,926.53, and the second highest generated month is November. 



# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Which region generates the most revenue, and how does the sales volume(units sold) compare to other regions?
# [Analysis + chart]
region_revenue = df[df["region"] != "Unknown"].groupby("region").agg({"revenue": "sum", "quantity_sold": "sum"}).reset_index()

region_revenue = region_revenue.sort_values("revenue", ascending=False)

print("\nBusiness Question 3:")
print(region_revenue)

# Chart 
plt.figure(figsize=(10, 6))

bars = plt.bar(region_revenue["region"], region_revenue["revenue"], color="steelblue")

plt.bar_label(bars, labels=[f"{quantity:,.0f} units" for quantity in region_revenue["quantity_sold"]], padding=3)

plt.title("Total Revenue and Units Sold by Region")
plt.xlabel("Region")
plt.ylabel("Revenue ($)")
plt.ylim(0, region_revenue["revenue"].max() * 1.15)
plt.tight_layout()
plt.savefig("charts/q3_revenue_by_region.png", dpi=150, bbox_inches="tight")
plt.show()


# A finding was that the South generated the highest revenue at $618,133.40 and also sold the most units at 5,282,
# which places it at 34.47% more units that North. 




# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")

