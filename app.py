import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Segmentation Dashboard")
st.write("Analyze customer behaviour and purchasing patterns.")

# Load Dataset
df = pd.read_csv("segmented_customers.csv")

# Sidebar
st.sidebar.title("Dashboard Filters")

gender = st.sidebar.multiselect(
    "Select Gender",
    options=df["Gender"].unique(),
    default=df["Gender"].unique()
)

filtered_df = df[df["Gender"].isin(gender)]

# KPI Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(filtered_df))
col2.metric("Average Income", round(filtered_df["AnnualIncome"].mean(), 2))
col3.metric("Average Spending", round(filtered_df["SpendingScore"].mean(), 2))
col4.metric("Customer Segments", filtered_df["Cluster"].nunique())

st.divider()

# Customer Data
st.subheader("Customer Data")
st.dataframe(filtered_df, use_container_width=True)

# Gender Distribution
st.subheader("Gender Distribution")
fig, ax = plt.subplots()
sns.countplot(data=filtered_df, x="Gender", ax=ax)
st.pyplot(fig)
plt.close(fig)

# Income Distribution
st.subheader("Annual Income Distribution")
fig, ax = plt.subplots()
sns.histplot(data=filtered_df, x="AnnualIncome", kde=True, ax=ax)
st.pyplot(fig)
plt.close(fig)

# Spending Distribution
st.subheader("Spending Score Distribution")
fig, ax = plt.subplots()
sns.histplot(data=filtered_df, x="SpendingScore", kde=True, ax=ax)
st.pyplot(fig)
plt.close(fig)

# Customer Segmentation
st.subheader("Customer Segmentation")
fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(
    data=filtered_df,
    x="AnnualIncome",
    y="SpendingScore",
    hue="Cluster",
    palette="viridis",
    s=100,
    ax=ax
)
st.pyplot(fig)
plt.close(fig)

# Cluster Summary
st.subheader("Customer Segment Summary")
summary = filtered_df.groupby("Cluster")[
    ["AnnualIncome", "SpendingScore", "PurchaseFrequency", "TotalPurchases"]
].mean()

st.dataframe(summary, use_container_width=True)

# Download Results
st.subheader("Download Customer Data")

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Segmentation CSV",
    data=csv,
    file_name="customer_segments.csv",
    mime="text/csv"
)

st.success("Customer Segmentation Dashboard Loaded Successfully!")