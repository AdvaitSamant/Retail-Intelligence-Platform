"""
pages/3_Data_Analysis.py

Tabbed statistical analysis workspace: overview, descriptive statistics,
uniques/nulls, correlation, and distribution shape metrics.
"""

import streamlit as st

from utils.filters import render_global_filters
from utils.statistics import (
    correlation_matrix,
    data_types,
    dataset_overview,
    distribution_summary,
    memory_usage_by_column,
    missing_values,
    mode_values,
    numerical_summary,
    unique_values,
)
from utils.style import inject_custom_css

st.set_page_config(page_title="Data Analysis", layout="wide")
inject_custom_css()

st.title("Data Analysis")
st.caption("Explore your dataset's shape, quality, and statistical properties.")

if st.session_state.get("df") is None:
    st.warning("Upload a dataset first.")
    st.stop()

full_df = st.session_state.df
df = render_global_filters(full_df)

if df.empty:
    st.warning("No rows match the current filters. Adjust filters in the sidebar.")
    st.stop()

overview = dataset_overview(df)

st.subheader("Summary")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows", f"{overview['rows']:,}")
c2.metric("Numeric Columns", overview["numeric_columns"])
c3.metric("Categorical Columns", overview["categorical_columns"])
c4.metric("Missing %", f"{overview['missing_percentage']}%")
c5.metric("Duplicate %", f"{overview['duplicate_percentage']}%")

st.divider()

tabs = st.tabs([
    "Overview", "Descriptive Statistics", "Unique & Null Values",
    "Correlation", "Distribution Shape", "Types & Memory",
])

with tabs[0]:
    st.subheader("Dataset Overview")
    st.dataframe(df.head(20), use_container_width=True)

with tabs[1]:
    st.subheader("Descriptive Statistics")
    st.dataframe(numerical_summary(df), use_container_width=True)

with tabs[2]:
    left, right = st.columns(2)

    with left:
        st.subheader("Unique Values")
        st.dataframe(unique_values(df).rename("Unique Count"), use_container_width=True)

    with right:
        st.subheader("Null Values")
        st.dataframe(missing_values(df).rename("Missing Count"), use_container_width=True)

    st.subheader("Most Frequent Value (Mode) per Column")
    st.dataframe(mode_values(df), use_container_width=True)

with tabs[3]:
    st.subheader("Correlation Matrix")
    corr = correlation_matrix(df)

    if corr.empty:
        st.info("At least two numeric columns are required for a correlation matrix.")
    else:
        st.dataframe(corr.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1), use_container_width=True)

with tabs[4]:
    st.subheader("Skewness, Kurtosis, Variance, Std Dev, Median")
    dist_summary = distribution_summary(df)

    if dist_summary.empty:
        st.info("No numeric columns available for distribution analysis.")
    else:
        st.dataframe(dist_summary, use_container_width=True)

with tabs[5]:
    left, right = st.columns(2)

    with left:
        st.subheader("Data Types")
        st.dataframe(data_types(df).rename("Type"), use_container_width=True)

    with right:
        st.subheader("Memory Usage (KB) by Column")
        st.dataframe(memory_usage_by_column(df).rename("KB"), use_container_width=True)
