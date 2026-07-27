"""
pages/4_Visualization.py

Full BI-style visualization builder: 13 chart types with configurable
axes, color/size/facet encodings, aggregation, sorting, Top-N, and theme,
plus PNG/SVG export.
"""

import streamlit as st

from utils.exporter import chart_to_png, chart_to_svg
from utils.filters import render_global_filters
from utils.helpers import all_columns, categorical_columns, numeric_columns
from utils.style import inject_custom_css
from utils.visualization import (
    AVAILABLE_THEMES,
    ChartValidationError,
    SINGLE_AXIS_CHARTS,
    SUPPORTED_CHART_TYPES,
    create_chart,
)

st.set_page_config(page_title="Visualization", layout="wide")
inject_custom_css()

st.title("Visualization")
st.caption("Build interactive, presentation-ready charts from your dataset.")

if st.session_state.get("df") is None:
    st.warning("Upload a dataset first.")
    st.stop()

full_df = st.session_state.df
df = render_global_filters(full_df)

if df.empty:
    st.warning("No rows match the current filters. Adjust filters in the sidebar.")
    st.stop()

columns = all_columns(df)
numeric_cols = numeric_columns(df)
categorical_cols = categorical_columns(df)

st.subheader("Chart Configuration")

config_col1, config_col2, config_col3 = st.columns(3)

with config_col1:
    chart_type = st.selectbox("Chart Type", SUPPORTED_CHART_TYPES)
    x_axis = st.selectbox("X Axis", columns)

with config_col2:
    if chart_type not in SINGLE_AXIS_CHARTS:
        y_axis = st.selectbox("Y Axis", [c for c in columns if c != x_axis] or columns)
    elif chart_type == "Pie":
        y_axis = st.selectbox("Values (optional)", ["None"] + numeric_cols)
        y_axis = None if y_axis == "None" else y_axis
    elif chart_type in {"Treemap", "Sunburst"}:
        y_axis = st.selectbox("Values", ["None"] + numeric_cols)
        y_axis = None if y_axis == "None" else y_axis
    else:
        y_axis = None

    color_col = st.selectbox("Color", ["None"] + columns)
    color_col = None if color_col == "None" else color_col

with config_col3:
    size_col = None
    if chart_type == "Bubble":
        size_col = st.selectbox("Size", ["None"] + numeric_cols)
        size_col = None if size_col == "None" else size_col

    facet_col = st.selectbox("Facet", ["None"] + categorical_cols)
    facet_col = None if facet_col == "None" else facet_col

    theme = st.selectbox("Chart Theme", AVAILABLE_THEMES)

with st.expander("Advanced: Aggregation, Sorting & Top N"):
    adv_col1, adv_col2, adv_col3 = st.columns(3)

    with adv_col1:
        aggregation = st.selectbox(
            "Aggregation", ["none", "sum", "mean", "median", "count", "min", "max"],
        )

    with adv_col2:
        sort_order = st.selectbox("Sorting", ["none", "ascending", "descending"])

    with adv_col3:
        top_n = st.number_input("Top N (0 = all)", min_value=0, value=0, step=1)
        top_n = top_n or None

st.divider()

if st.button("Generate Visualization", type="primary"):
    try:
        fig = create_chart(
            df,
            chart_type=chart_type,
            x=x_axis,
            y=y_axis,
            color=color_col,
            size=size_col,
            facet=facet_col,
            aggregation=aggregation,
            sort_order=sort_order,
            top_n=top_n,
            theme=theme,
        )

        st.session_state["last_chart"] = fig
        st.plotly_chart(fig, use_container_width=True)

        download_col1, download_col2 = st.columns(2)

        with download_col1:
            try:
                png_bytes = chart_to_png(fig)
                st.download_button(
                    "Download as PNG", data=png_bytes,
                    file_name="chart.png", mime="image/png",
                )
            except RuntimeError as exc:
                st.caption(str(exc))

        with download_col2:
            try:
                svg_bytes = chart_to_svg(fig)
                st.download_button(
                    "Download as SVG", data=svg_bytes,
                    file_name="chart.svg", mime="image/svg+xml",
                )
            except RuntimeError as exc:
                st.caption(str(exc))

    except ChartValidationError as exc:
        st.error(str(exc))
