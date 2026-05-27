import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
import numpy as np

# Load dataset
sales = pd.read_csv("data/sales_data.csv")

# Convert date
sales["Date"] = pd.to_datetime(sales["Date"])

print("Dataset Loaded Successfully")

# =================================
# DESCRIPTIVE STATISTICS
# =================================

print("\n===== Descriptive Statistics =====")

print("\nMean:", sales["Total_Sales"].mean())
print("Median:", sales["Total_Sales"].median())
print("Mode:", sales["Total_Sales"].mode()[0])
print("Standard Deviation:", sales["Total_Sales"].std())

# =================================
# HISTOGRAM
# =================================

plt.figure(figsize=(8,5))
sns.histplot(sales["Total_Sales"], kde=True)

plt.title("Sales Distribution")
plt.xlabel("Total Sales")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("visualizations/histogram.png")
plt.show()

# =================================
# CORRELATION
# =================================

correlation = sales[
    ["Quantity", "Price", "Total_Sales"]
].corr()

print("\n===== Correlation Matrix =====")
print(correlation)

plt.figure(figsize=(6,5))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig(
    "visualizations/correlation_heatmap.png"
)

plt.show()

# =================================
# HYPOTHESIS TEST
# =================================

phone = sales[
    sales["Product"]=="Phone"
]["Total_Sales"]

laptop = sales[
    sales["Product"]=="Laptop"
]["Total_Sales"]

t_stat,p_value = stats.ttest_ind(
    phone,
    laptop
)

print("\n===== Hypothesis Test =====")

print("T-value:",t_stat)
print("P-value:",p_value)

if p_value < 0.05:
    print("Result: Significant difference found")
else:
    print("Result: No significant difference found")

# =================================
# CONFIDENCE INTERVAL
# =================================

confidence = 0.95

mean = np.mean(
    sales["Total_Sales"]
)

sem = stats.sem(
    sales["Total_Sales"]
)

margin = sem * stats.t.ppf(
    (1+confidence)/2,
    len(sales)-1
)

print("\n===== Confidence Interval =====")

print(
    round(mean-margin,2),
    "to",
    round(mean+margin,2)
)

# =================================
# REGRESSION ANALYSIS
# =================================

X = sales[["Quantity"]]
y = sales["Total_Sales"]

model = LinearRegression()

model.fit(X,y)

r2 = model.score(X,y)

print("\n===== Regression Analysis =====")
print("R² Score:",round(r2,4))

print("\nAnalysis Completed Successfully")