import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# -----------------------------
# 1. LOAD DATA
# -----------------------------
sales_df = pd.read_csv("sales_data (5).csv")
churn_df = pd.read_csv("customer_churn (2).csv")

sales_df["Date"] = pd.to_datetime(sales_df["Date"], format="%d-%m-%Y")

print("Datasets loaded successfully\n")

# -----------------------------
# 2. DATA CLEANING
# -----------------------------
sales_df.dropna(inplace=True)
churn_df.dropna(inplace=True)

# -----------------------------
# 3. DESCRIPTIVE STATISTICS
# -----------------------------
print("===== DESCRIPTIVE STATISTICS =====")
print(sales_df[["Quantity", "Price", "Total_Sales"]].describe())

mean_sales = sales_df["Total_Sales"].mean()
median_sales = sales_df["Total_Sales"].median()
std_sales = sales_df["Total_Sales"].std()

# -----------------------------
# 4. CORRELATION ANALYSIS
# -----------------------------
correlation = sales_df[["Quantity", "Price", "Total_Sales"]].corr()

plt.figure()
sns.heatmap(correlation, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# 5. HYPOTHESIS TEST 1
# One-Sample T-Test
# -----------------------------
t_stat1, p_val1 = stats.ttest_1samp(sales_df["Total_Sales"], 150000)

# -----------------------------
# 6. HYPOTHESIS TEST 2
# Independent T-Test (Laptop vs Phone)
# -----------------------------
laptop_sales = sales_df[sales_df["Product"] == "Laptop"]["Total_Sales"]
phone_sales = sales_df[sales_df["Product"] == "Phone"]["Total_Sales"]

t_stat2, p_val2 = stats.ttest_ind(laptop_sales, phone_sales, equal_var=False)

# -----------------------------
# 7. HYPOTHESIS TEST 3
# ANOVA (Sales by Region)
# -----------------------------
region_groups = [
    group["Total_Sales"].values
    for name, group in sales_df.groupby("Region")
]

f_stat, p_val3 = stats.f_oneway(*region_groups)

# -----------------------------
# 8. MERGE WITH CUSTOMER CHURN DATA
# -----------------------------
customer_sales = sales_df.groupby("Customer_ID")["Total_Sales"].sum().reset_index()

merged_df = pd.merge(
    customer_sales,
    churn_df,
    on="Customer_ID",
    how="left"
)

# -----------------------------
# 9. VISUALIZATIONS
# -----------------------------
plt.figure()
sns.histplot(sales_df["Total_Sales"], kde=True)
plt.title("Sales Distribution")
plt.show()

plt.figure()
sns.boxplot(data=sales_df, x="Product", y="Total_Sales")
plt.title("Sales by Product")
plt.show()

# -----------------------------
# 10. OUTPUT RESULTS
# -----------------------------
print("\n===== HYPOTHESIS TEST RESULTS =====")
print("One-sample T-test p-value:", p_val1)
print("Independent T-test p-value:", p_val2)
print("ANOVA p-value:", p_val3)

print("\nMerged Customer + Churn Data (Sample):")
print(merged_df.head())

print("\nStatistical Business Analysis Completed Successfully ✅")
