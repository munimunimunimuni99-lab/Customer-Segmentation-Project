import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("customer_data.csv")

# Display Customer Data
print("\nCUSTOMER DATA")
print(df.head())

# Dataset Information
print("\nDATASET INFORMATION")
df.info()

# Dataset Statistics
print("\nCUSTOMER STATISTICS")
print(df.describe())

# Check Missing Values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Gender Distribution
print("\nGENDER DISTRIBUTION")
print(df["Gender"].value_counts())

# Average Income and Spending
print("\nAVERAGE ANNUAL INCOME:")
print(df["AnnualIncome"].mean())

print("\nAVERAGE SPENDING SCORE:")
print(df["SpendingScore"].mean())

# Graph 1: Gender Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender")
plt.title("Customer Gender Distribution")
plt.savefig("gender_distribution.png")
plt.close()

# Graph 2: Income Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="AnnualIncome", bins=10, kde=True)
plt.title("Annual Income Distribution")
plt.savefig("income_distribution.png")
plt.close()

# Graph 3: Spending Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="SpendingScore", bins=10, kde=True)
plt.title("Spending Score Distribution")
plt.savefig("spending_distribution.png")
plt.close()

# Graph 4: Income vs Spending
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="AnnualIncome",
                y="SpendingScore", hue="Gender")
plt.title("Annual Income vs Spending")
plt.savefig("income_vs_spending.png")
plt.close()

print("\nAll four graphs saved successfully!")

# Standardize Customer Data
X = df[["AnnualIncome", "SpendingScore"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
inertia = []

for i in range(1, 11):
    model = KMeans(n_clusters=i, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.savefig("elbow_method.png")
plt.close()

# K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Display Results
print("\nCUSTOMER SEGMENTATION RESULTS")
print(df[["CustomerID", "AnnualIncome",
          "SpendingScore", "Cluster"]])

# Cluster Summary
print("\nCLUSTER SUMMARY")
print(df.groupby("Cluster")[["AnnualIncome",
                             "SpendingScore"]].mean())

# Customer Segmentation Graph
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="AnnualIncome",
                y="SpendingScore", hue="Cluster",
                palette="viridis", s=100)
plt.title("Customer Segmentation Using K-Means")
plt.savefig("customer_segments.png")
plt.close()

# Save Results
df.to_csv("segmented_customers.csv", index=False)

print("\nCUSTOMER SEGMENTATION COMPLETED!")
print("Segmented dataset saved successfully!")