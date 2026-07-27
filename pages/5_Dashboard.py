"""
pages/5_Dashboard.py

The main BI-style dashboard: KPI cards, data quality gauge, dataset
preview, missing value and correlation views, distributions, automated
insights, and export options.
"""

import pandas as pd
import streamlit as st

from utils.exporter import chart_to_png, dataframe_to_csv, dataframe_to_excel, generate_pdf_report
from utils.filters import render_global_filters
from utils.helpers import (
    calculate_data_quality_score,
    categorical_columns,
    format_bytes_to_mb,
    numeric_columns,
    quality_score_label,
)
from utils.insights import generate_insights
from utils.style import inject_custom_css
from utils.visualization import create_chart, gauge_chart

st.set_page_config(page_title="Dashboard", layout="wide")
inject_custom_css()

st.title("Dashboard")
st.caption("A live, at-a-glance business intelligence overview of your dataset.")

if st.session_state.get("df") is None:
    st.warning("Please upload a dataset first.")
    st.stop()

full_df = st.session_state.df
df = render_global_filters(full_df)

if df.empty:
    st.warning("No rows match the current filters. Adjust filters in the sidebar.")
    st.stop()

# ======================================
# KPI CARDS
# ======================================

rows = len(df)
columns = len(df.columns)
missing = int(df.isnull().sum().sum())
duplicates = int(df.duplicated().sum())
memory_mb = format_bytes_to_mb(df.memory_usage(deep=True).sum())
quality = calculate_data_quality_score(df)

kpi_cols = st.columns(6)
kpi_cols[0].metric("Rows", f"{rows:,}")
kpi_cols[1].metric("Columns", columns)
kpi_cols[2].metric("Missing Values", f"{missing:,}")
kpi_cols[3].metric("Duplicate Rows", f"{duplicates:,}")
kpi_cols[4].metric("Memory (MB)", memory_mb)
kpi_cols[5].metric(
    "Data Quality Score",
    f"{quality['score']}/100",
    help=quality_score_label(quality["score"]),
)

st.divider()

# ======================================
# QUALITY GAUGE + PREVIEW
# ======================================

gauge_col, preview_col = st.columns([1, 2])

with gauge_col:
    st.subheader("Data Quality")
    st.plotly_chart(gauge_chart(quality["score"]), use_container_width=True)

    with st.expander("Score Breakdown"):
        for factor, penalty in quality["breakdown"].items():
            st.write(f"**{factor}:** -{penalty} pts")

with preview_col:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(15), use_container_width=True, height=340)

st.divider()

# ======================================
# COLUMN TYPES + MISSING VALUES
# ======================================

left, right = st.columns(2)

with left:
    st.subheader("Column Types")
    dtypes = pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str)})
    st.dataframe(dtypes, use_container_width=True, height=320)

with right:
    st.subheader("Missing Value Summary")

    missing_df = df.isnull().sum().reset_index()
    missing_df.columns = ["Column", "Missing"]
    missing_df = missing_df[missing_df["Missing"] > 0]

    if missing_df.empty:
        st.success("No missing values found.")
    else:
        fig = create_chart(
            missing_df, "Bar", x="Column", y="Missing",
            title="Missing Values by Column", theme="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# ======================================
# CORRELATION HEATMAP
# ======================================

numeric_df = df.select_dtypes(include="number")

if numeric_df.shape[1] >= 2:
    st.subheader("Correlation Heatmap")
    fig = create_chart(df, "Heatmap", x="_", theme="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ======================================
# DISTRIBUTIONS
# ======================================

dist_left, dist_right = st.columns(2)

with dist_left:
    numeric_cols = numeric_columns(df)

    if numeric_cols:
        st.subheader("Numeric Distribution")
        selected_numeric = st.selectbox("Numeric Column", numeric_cols, key="dash_numeric")
        fig = create_chart(df, "Histogram", x=selected_numeric, theme="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

with dist_right:
    categorical_cols = categorical_columns(df)

    if categorical_cols:
        st.subheader("Categorical Distribution")
        selected_cat = st.selectbox("Categorical Column", categorical_cols, key="dash_categorical")

        counts = df[selected_cat].value_counts().reset_index()
        counts.columns = [selected_cat, "Count"]

        fig = create_chart(
            counts, "Bar", x=selected_cat, y="Count",
            title=f"Distribution of {selected_cat}", theme="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# ======================================
# SUMMARY STATISTICS
# ======================================

st.subheader("Summary Statistics")
st.dataframe(df.describe(include="all"), use_container_width=True)

st.divider()

# ======================================
# AUTOMATED INSIGHTS (Feature 6)
# ======================================

st.subheader("Automated Insights")

insights = generate_insights(df)

if not insights:
    st.info("Not enough data to generate insights yet.")
else:
    insight_cols = st.columns(3)

    for i, insight in enumerate(insights):
        with insight_cols[i % 3]:
            st.metric(insight["title"], insight["value"])
            st.caption(insight["description"])

st.divider()

# ======================================
# EXPORT
# ======================================

st.subheader("Export")

export_col1, export_col2, export_col3 = st.columns(3)

with export_col1:
    st.download_button(
        "Download CSV", data=dataframe_to_csv(df),
        file_name="dataset.csv", mime="text/csv", use_container_width=True,
    )

with export_col2:
    st.download_button(
        "Download Excel", data=dataframe_to_excel(df),
        file_name="dataset.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

with export_col3:
    if st.button("Generate PDF Report", use_container_width=True):
        cleaning_log = (
            st.session_state.cleaning_history.log
            if st.session_state.get("cleaning_history") else []
        )

        chart_images = []
        try:
            missing_fig = create_chart(missing_df, "Bar", x="Column", y="Missing") if not missing_df.empty else None
            if missing_fig is not None:
                chart_images.append(chart_to_png(missing_fig))
        except RuntimeError:
            pass  # kaleido not installed; report generates without embedded charts

        pdf_bytes = generate_pdf_report(
            df, quality_score=quality, insights=insights,
            cleaning_log=cleaning_log, chart_images=chart_images or None,
            report_title="Retail Intelligence Platform Report",
        )

        st.download_button(
            "Download PDF Report", data=pdf_bytes,
            file_name="report.pdf", mime="application/pdf", use_container_width=True,
        )
