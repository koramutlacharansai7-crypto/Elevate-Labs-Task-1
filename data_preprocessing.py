import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Load Titanic dataset
df = pd.read_csv("data/titanic.csv")

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Dataset size
print("\nDataset Shape:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())
# Remove unnecessary columns
df = df.drop(columns=["deck", "embark_town", "alive",
                      "class", "who", "adult_male", "alone"])

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing age values with median
df["age"] = df["age"].fillna(df["age"].median())

# Fill missing embarked values with mode
df["embarked"] = df["embarked"].fillna(
    df["embarked"].mode()[0]
)

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records After Cleaning:")
print(df.duplicated().sum())

# Display cleaned dataset shape
print("\nCleaned Dataset Shape:")
print(df.shape)
# Convert categorical columns into numerical values
df = pd.get_dummies(
    df,
    columns=["sex", "embarked"],
    drop_first=True,
    dtype=int
)

# Display encoded dataset
print("\nDataset After Encoding:")
print(df.head())

print("\nEncoded Dataset Shape:")
print(df.shape)
# Feature Scaling
scaler = StandardScaler()

numeric_columns = ["age", "sibsp", "parch", "fare"]

df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

# Display scaled dataset
print("\nDataset After Feature Scaling:")
print(df.head())

# Save cleaned and scaled dataset
df.to_csv("data/cleaned_titanic.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Outlier Detection using Boxplot

plt.figure(figsize=(10, 6))

sns.boxplot(data=df[["age", "sibsp", "parch", "fare"]])

plt.title("Outlier Detection After Feature Scaling")
plt.xlabel("Features")
plt.ylabel("Scaled Values")

plt.tight_layout()

plt.savefig("screenshots/outlier_detection.png")

plt.show()

print("\nOutlier detection plot saved successfully!")
# Outlier Detection using Boxplot

plt.figure(figsize=(10, 6))

sns.boxplot(data=df[["age", "sibsp", "parch", "fare"]])

plt.title("Outlier Detection After Feature Scaling")
plt.xlabel("Features")
plt.ylabel("Scaled Values")

plt.tight_layout()
plt.savefig("screenshots/outlier_detection.png")
plt.show()

print("\nOutlier detection plot saved successfully!")
# Correlation Heatmap

plt.figure(figsize=(10, 8))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("screenshots/correlation_heatmap.png")
plt.show()

print("\nCorrelation heatmap saved successfully!")
# Correlation Heatmap

plt.figure(figsize=(10, 8))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("screenshots/correlation_heatmap.png")
plt.show()

print("\nCorrelation heatmap saved successfully!")
# Outlier Detection

plt.figure(figsize=(10, 6))

sns.boxplot(data=df[["age", "sibsp", "parch", "fare"]])

plt.title("Outlier Detection")
plt.tight_layout()
plt.savefig("screenshots/outlier_detection.png")
plt.close()

print("Outlier detection plot saved successfully!")


# Correlation Heatmap

plt.figure(figsize=(10, 8))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("screenshots/correlation_heatmap.png")
plt.close()

print("Correlation heatmap saved successfully!")