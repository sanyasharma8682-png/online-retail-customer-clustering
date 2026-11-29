
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Online Retail Customer Analytics",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Online Retail Customer Analytics")
st.caption("Advanced Machine Learning | Customer Behaviour Clustering")

# SIDEBAR
st.sidebar.title("Dashboard Menu")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

# LOAD DATA
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("Customer_Segmentation_Results.csv")
    except FileNotFoundError:
        st.warning("Please upload a CSV dataset.")
        st.stop()

df = df.loc[:, ~df.columns.astype(str).str.contains("^Unnamed")]

required = ["Recency", "Frequency", "Monetary"]

if not all(col in df.columns for col in required):
    st.error("Dataset must contain Recency, Frequency and Monetary columns.")
    st.stop()

for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required)
df = df[
    (df["Recency"] >= 0) &
    (df["Frequency"] >= 0) &
    (df["Monetary"] >= 0)
].copy()

if df.empty:
    st.error("No valid customer records found.")
    st.stop()

if "CustomerID" not in df.columns:
    df["CustomerID"] = range(1, len(df) + 1)

# CLUSTERING SETTINGS
st.sidebar.header("Advanced Clustering")

algorithm = st.sidebar.selectbox(
    "Select Algorithm",
    ["K-Means", "Hierarchical", "DBSCAN"]
)

features = st.sidebar.multiselect(
    "Select Features",
    required,
    default=required
)

if not features:
    st.warning("Please select at least one feature.")
    st.stop()

if algorithm in ["K-Means", "Hierarchical"]:
    n_clusters = st.sidebar.slider(
        "Number of Clusters",
        2,
        min(10, len(df) - 1),
        min(4, len(df) - 1)
    )
else:
    eps = st.sidebar.slider(
        "DBSCAN Epsilon",
        0.1, 3.0, 0.7, 0.1
    )
    min_samples = st.sidebar.slider(
        "Minimum Samples", 2, 20, 5
    )

run = st.sidebar.button("Run Clustering", type="primary")

# PREPARE DATA
X = df[features].astype(float)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# RUN ALGORITHM
settings = (
    algorithm,
    tuple(features),
    n_clusters if algorithm != "DBSCAN" else eps,
    None if algorithm != "DBSCAN" else min_samples
)

if "cluster_settings" not in st.session_state:
    st.session_state.cluster_settings = None

if run or st.session_state.cluster_settings != settings:
    if algorithm == "K-Means":
        model = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )
        labels = model.fit_predict(X_scaled)

    elif algorithm == "Hierarchical":
        model = AgglomerativeClustering(
            n_clusters=n_clusters
        )
        labels = model.fit_predict(X_scaled)

    else:
        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )
        labels = model.fit_predict(X_scaled)

    df["Cluster"] = labels
    df["Customer_Segment"] = df["Cluster"].apply(
        lambda x: "Noise / Outlier" if x == -1
        else f"Cluster {x}"
    )

    st.session_state.cluster_data = df.copy()
    st.session_state.cluster_labels = labels
    st.session_state.cluster_scaled = X_scaled
    st.session_state.cluster_settings = settings

result = st.session_state.cluster_data.copy()

# FILTERS
st.sidebar.header("Customer Filters")

segments = sorted(result["Customer_Segment"].unique())

selected_segments = st.sidebar.multiselect(
    "Select Customer Segment",
    segments,
    default=segments
)

filtered = result[
    result["Customer_Segment"].isin(selected_segments)
].copy()

# DASHBOARD METRICS
st.subheader("Business Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", f"{len(filtered):,}")
c2.metric("Total Revenue", f"£{filtered['Monetary'].sum():,.2f}")
c3.metric("Average Spending", f"£{filtered['Monetary'].mean():,.2f}")
c4.metric(
    "Total Clusters",
    result.loc[result["Cluster"] != -1, "Cluster"].nunique()
)

st.divider()

# NAVIGATION
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview",
    "Cluster Analysis",
    "Advanced Graphs",
    "Customer Data",
    "Downloads"
])

# TAB 1: OVERVIEW
with tab1:
    st.subheader("Customer Segment Distribution")

    left, right = st.columns(2)

    with left:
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
        revenue = filtered.groupby(
            "Customer_Segment"
        )["Monetary"].sum().reset_index()

        fig = px.bar(
            revenue,
            x="Customer_Segment",
            y="Monetary",
            color="Customer_Segment",
            title="Revenue by Customer Segment"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("RFM Summary")

    summary = filtered.groupby("Customer_Segment").agg(
        Customers=("CustomerID", "count"),
        Average_Recency=("Recency", "mean"),
        Average_Frequency=("Frequency", "mean"),
        Average_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum")
    ).round(2)

    st.dataframe(summary, use_container_width=True)

# TAB 2: CLUSTER ANALYSIS
with tab2:
    st.subheader("Customer Cluster Visualization")

    x_feature = st.selectbox(
        "X Axis",
        features,
        index=0
    )

    y_feature = st.selectbox(
        "Y Axis",
        features,
        index=min(1, len(features)-1)
    )

    fig = px.scatter(
        filtered,
        x=x_feature,
        y=y_feature,
        color="Customer_Segment",
        hover_data=["CustomerID", "Recency", "Frequency", "Monetary"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("3D Cluster Graph")

    fig3d = px.scatter_3d(
        filtered,
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Customer_Segment",
        hover_data=["CustomerID"]
    )

    st.plotly_chart(fig3d, use_container_width=True)

# TAB 3: ADVANCED GRAPHS
with tab3:
    st.subheader("Advanced Customer Analysis")

    fig = px.scatter(
        filtered,
        x="Frequency",
        y="Monetary",
        color="Customer_Segment",
        size="Monetary",
        hover_data=["Recency", "CustomerID"],
        title="Frequency vs Monetary"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        filtered,
        x="Recency",
        y="Frequency",
        color="Customer_Segment",
        title="Recency vs Frequency"
    )

    st.plotly_chart(fig, use_container_width=True)

    # SILHOUETTE SCORE
    labels = st.session_state.cluster_labels
    unique_labels = np.unique(labels)

    st.subheader("Clustering Quality")

    if len(unique_labels) >= 2 and len(unique_labels) < len(labels):
        score = silhouette_score(
            st.session_state.cluster_scaled,
            labels
        )
        st.metric("Silhouette Score", f"{score:.3f}")
    else:
        st.info("Silhouette Score is not available for this clustering.")

    # ELBOW METHOD
    if algorithm == "K-Means":
        st.subheader("Elbow Method")

        max_k = min(10, len(df) - 1)

        if max_k >= 2:
            inertia = []

            for k in range(2, max_k + 1):
                km = KMeans(
                    n_clusters=k,
                    random_state=42,
                    n_init=10
                )
                km.fit(X_scaled)
                inertia.append(km.inertia_)

            elbow_df = pd.DataFrame({
                "Clusters": range(2, max_k + 1),
                "Inertia": inertia
            })

            fig = px.line(
                elbow_df,
                x="Clusters",
                y="Inertia",
                markers=True,
                title="K-Means Elbow Curve"
            )

            st.plotly_chart(fig, use_container_width=True)

# TAB 4: CUSTOMER DATA
with tab4:
    st.subheader("Complete Customer Details")

    st.dataframe(
        filtered,
        use_container_width=True,
        height=450
    )

    st.write("Total Records:", len(filtered))

# TAB 5: DOWNLOADS
with tab5:
    st.subheader("Download Your Results")

    all_csv = result.to_csv(index=False).encode("utf-8")
    filtered_csv = filtered.to_csv(index=False).encode("utf-8")

    summary_csv = result.groupby("Customer_Segment").agg(
        Customers=("CustomerID", "count"),
        Revenue=("Monetary", "sum"),
        Average_Recency=("Recency", "mean"),
        Average_Frequency=("Frequency", "mean"),
        Average_Monetary=("Monetary", "mean")
    ).round(2).to_csv().encode("utf-8")

    st.download_button(
        "Download Complete Clustered CSV",
        all_csv,
        "Customer_Clustering_Results.csv",
        "text/csv"
    )

    st.download_button(
        "Download Filtered Customer CSV",
        filtered_csv,
        "Filtered_Customers.csv",
        "text/csv"
    )

    st.download_button(
        "Download Cluster Summary CSV",
        summary_csv,
        "Cluster_Summary.csv",
        "text/csv"
    )

    report = f"""
ONLINE RETAIL CUSTOMER CLUSTERING REPORT

Total Customers: {len(result)}
Total Revenue: {result['Monetary'].sum():.2f}
Clustering Algorithm: {algorithm}
Total Clusters: {result.loc[result['Cluster'] != -1, 'Cluster'].nunique()}

CLUSTER SUMMARY

{result.groupby('Customer_Segment')[required].mean().round(2).to_string()}
"""

    st.download_button(
        "Download Analysis Report",
        report,
        "Customer_Analysis_Report.txt",
        "text/plain"
    )

st.success("Customer Analytics Dashboard Loaded Successfully!")
st.caption("Developed using Python, Pandas, Streamlit, Plotly and Scikit-learn.")
