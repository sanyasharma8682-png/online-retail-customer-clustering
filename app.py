
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Retail Customer Analytics",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Online Retail Customer Analytics")
st.caption("Machine Learning | Customer Behavior Clustering")

df = pd.read_csv("Customer_Segmentation_Results.csv")

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

required = [
    "Customer_Segment", "Cluster",
    "Recency", "Frequency", "Monetary"
]

if not all(col in df.columns for col in required):
    st.error("Required project columns are missing.")
    st.stop()

# Sidebar
st.sidebar.title("Dashboard Filters")

segments = sorted(df["Customer_Segment"].dropna().unique())

selected_segments = st.sidebar.multiselect(
    "Select Customer Segment",
    segments,
    default=segments
)

filtered = df[df["Customer_Segment"].isin(selected_segments)]

# KPI metrics
c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", f"{len(filtered):,}")
c2.metric("Total Revenue", f"£{filtered['Monetary'].sum():,.2f}")
c3.metric("Average Spending", f"£{filtered['Monetary'].mean():,.2f}")
c4.metric("Customer Segments", filtered["Cluster"].nunique())

st.divider()

# Segment distribution
left, right = st.columns(2)

with left:
    st.subheader("Customer Segment Distribution")

    distribution = filtered["Customer_Segment"].value_counts().reset_index()
    distribution.columns = ["Segment", "Customers"]

    fig = px.pie(
        distribution,
        names="Segment",
        values="Customers",
        hole=0.45
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Revenue by Customer Segment")

    revenue = filtered.groupby(
        "Customer_Segment"
    )["Monetary"].sum().reset_index()

    fig = px.bar(
        revenue,
        x="Customer_Segment",
        y="Monetary",
        color="Customer_Segment",
        title="Total Revenue"
    )

    st.plotly_chart(fig, use_container_width=True)

# RFM analysis
st.subheader("Customer Behaviour Analysis")

fig = px.scatter(
    filtered,
    x="Frequency",
    y="Monetary",
    color="Customer_Segment",
    hover_data=["Recency", "Cluster"],
    title="Frequency vs Monetary Value"
)

st.plotly_chart(fig, use_container_width=True)

# RFM summary
st.subheader("RFM Segment Summary")

summary = filtered.groupby("Customer_Segment").agg(
    Customers=("Cluster", "count"),
    Average_Recency=("Recency", "mean"),
    Average_Frequency=("Frequency", "mean"),
    Average_Monetary=("Monetary", "mean")
).round(2)

st.dataframe(summary, use_container_width=True)

# Customer data
st.subheader("Customer Details")

st.dataframe(
    filtered.reset_index(drop=True),
    use_container_width=True
)

# Download
csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Customer Data CSV",
    data=csv,
    file_name="Customer_Segmentation.csv",
    mime="text/csv"
)

st.success("Customer segmentation dashboard loaded successfully!")
st.caption("Developed using Python, Pandas, Plotly and K-Means Clustering.")
