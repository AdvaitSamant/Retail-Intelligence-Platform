"""
visualization.py

Chart-building engine for the Visualization and Dashboard pages. Centers
around `create_chart`, a single entry point that validates inputs and
dispatches to the appropriate Plotly Express chart type, with consistent
titles, axis labels, hover info, and theming applied everywhere.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SUPPORTED_CHART_TYPES: List[str] = [
    "Scatter", "Bar", "Line", "Histogram", "Box", "Pie", "Heatmap",
    "Area", "Violin", "Bubble", "Treemap", "Sunburst", "Density",
]

# Charts that only require a single axis (x)
SINGLE_AXIS_CHARTS = {"Histogram", "Pie", "Heatmap", "Treemap", "Sunburst", "Density"}

AVAILABLE_THEMES: List[str] = [
    "plotly", "plotly_white", "plotly_dark", "ggplot2", "seaborn", "simple_white",
]


class ChartValidationError(ValueError):
    """Raised when the requested chart configuration is invalid."""


def validate_chart_inputs(
    df: pd.DataFrame,
    chart_type: str,
    x: Optional[str],
    y: Optional[str],
) -> None:
    """
    Validate that the requested chart configuration is possible given the
    dataset, raising a clear error message otherwise.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset being visualized.
    chart_type : str
        The requested chart type.
    x : str, optional
        The requested x-axis column.
    y : str, optional
        The requested y-axis column.

    Raises
    ------
    ChartValidationError
        If the dataset is empty, the chart type is unsupported, required
        columns are missing, or a numeric-only chart is requested on
        non-numeric data.
    """
    if df is None or df.empty:
        raise ChartValidationError("The dataset is empty. Upload or restore data before charting.")

    if chart_type not in SUPPORTED_CHART_TYPES:
        raise ChartValidationError(f"Unsupported chart type: '{chart_type}'.")

    if x is None:
        raise ChartValidationError("Please select an X axis column.")

    if chart_type not in SINGLE_AXIS_CHARTS and y is None:
        raise ChartValidationError(f"Chart type '{chart_type}' requires a Y axis column.")

    numeric_only_charts = {"Histogram", "Density", "Heatmap"}

    if chart_type in numeric_only_charts:
        target_col = x
        if target_col is not None and target_col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[target_col]) and chart_type != "Heatmap":
                raise ChartValidationError(
                    f"Chart type '{chart_type}' requires a numeric column, but '{target_col}' is not numeric."
                )

    if chart_type == "Heatmap":
        numeric_cols = df.select_dtypes(include="number").columns
        if len(numeric_cols) < 2:
            raise ChartValidationError("Heatmap requires at least two numeric columns for correlation.")


def _apply_aggregation(
    df: pd.DataFrame,
    x: str,
    y: Optional[str],
    color: Optional[str],
    aggregation: str,
) -> pd.DataFrame:
    """
    Group the dataset by x (and color, if provided) and aggregate y using
    the requested function. Returns the original DataFrame unchanged if
    aggregation is "none" or inputs are insufficient.
    """
    if aggregation == "none" or y is None:
        return df

    group_cols = [x] if color is None or color == x else [x, color]

    agg_map = {
        "sum": "sum", "mean": "mean", "median": "median",
        "count": "count", "min": "min", "max": "max",
    }

    if aggregation not in agg_map:
        return df

    grouped = df.groupby(group_cols, as_index=False)[y].agg(agg_map[aggregation])
    return grouped


def _apply_sort_and_top_n(
    df: pd.DataFrame,
    y_col: Optional[str],
    sort_order: str,
    top_n: Optional[int],
) -> pd.DataFrame:
    """Apply sorting and Top-N filtering to a (possibly aggregated) DataFrame."""
    result = df

    if y_col and y_col in result.columns and sort_order != "none":
        ascending = sort_order == "ascending"
        result = result.sort_values(by=y_col, ascending=ascending)

    if top_n and top_n > 0:
        result = result.head(top_n)

    return result


def create_chart(
    df: pd.DataFrame,
    chart_type: str,
    x: Optional[str] = None,
    y: Optional[str] = None,
    color: Optional[str] = None,
    size: Optional[str] = None,
    facet: Optional[str] = None,
    aggregation: str = "none",
    sort_order: str = "none",
    top_n: Optional[int] = None,
    theme: str = "plotly_white",
    title: Optional[str] = None,
) -> go.Figure:
    """
    Build a Plotly figure for the given configuration. This is the single
    entry point used by the Visualization page.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to chart (should already reflect any global filters).
    chart_type : str
        One of the values in SUPPORTED_CHART_TYPES.
    x : str, optional
        Column to use for the X axis / names / path root.
    y : str, optional
        Column to use for the Y axis / values.
    color : str, optional
        Column to color/group by.
    size : str, optional
        Column to size markers by (Bubble charts).
    facet : str, optional
        Column to facet (small multiples) by.
    aggregation : str
        One of "none", "sum", "mean", "median", "count", "min", "max".
    sort_order : str
        One of "none", "ascending", "descending".
    top_n : int, optional
        If set, keep only the top N rows after sorting/aggregation.
    theme : str
        A Plotly template name, e.g. "plotly_white" or "plotly_dark".
    title : str, optional
        Custom chart title. A sensible default is generated if omitted.

    Returns
    -------
    go.Figure
        The constructed Plotly figure, styled consistently.

    Raises
    ------
    ChartValidationError
        If the requested configuration is invalid for the given dataset.
    """
    validate_chart_inputs(df, chart_type, x, y)

    working_df = _apply_aggregation(df, x, y, color, aggregation)
    working_df = _apply_sort_and_top_n(working_df, y, sort_order, top_n)

    chart_title = title or f"{chart_type} of {y + ' by ' if y else ''}{x}".strip()
    common_kwargs = dict(template=theme, title=chart_title)

    if chart_type == "Scatter":
        fig = px.scatter(working_df, x=x, y=y, color=color, facet_col=facet, **common_kwargs)

    elif chart_type == "Bar":
        fig = px.bar(working_df, x=x, y=y, color=color, facet_col=facet, **common_kwargs)

    elif chart_type == "Line":
        fig = px.line(working_df, x=x, y=y, color=color, facet_col=facet, **common_kwargs)

    elif chart_type == "Histogram":
        fig = px.histogram(working_df, x=x, color=color, facet_col=facet, **common_kwargs)

    elif chart_type == "Box":
        fig = px.box(working_df, x=x, y=y, color=color, facet_col=facet, **common_kwargs)

    elif chart_type == "Pie":
        fig = px.pie(working_df, names=x, values=y, **common_kwargs)

    elif chart_type == "Heatmap":
        corr = working_df.corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", **common_kwargs)

    elif chart_type == "Area":
        fig = px.area(working_df, x=x, y=y, color=color, facet_col=facet, **common_kwargs)

    elif chart_type == "Violin":
        fig = px.violin(working_df, x=x, y=y, color=color, box=True, facet_col=facet, **common_kwargs)

    elif chart_type == "Bubble":
        fig = px.scatter(
            working_df, x=x, y=y, size=size, color=color, facet_col=facet, **common_kwargs
        )

    elif chart_type == "Treemap":
        path = [c for c in [color, x] if c]
        fig = px.treemap(working_df, path=path or [x], values=y, **common_kwargs)

    elif chart_type == "Sunburst":
        path = [c for c in [color, x] if c]
        fig = px.sunburst(working_df, path=path or [x], values=y, **common_kwargs)

    elif chart_type == "Density":
        fig = px.density_contour(working_df, x=x, y=y, color=color, **common_kwargs)
        fig.update_traces(contours_coloring="fill", contours_showlabels=True)

    else:
        raise ChartValidationError(f"Unsupported chart type: '{chart_type}'.")

    fig.update_layout(
        margin=dict(l=40, r=40, t=60, b=40),
        legend_title_text=color or "",
        hovermode="closest",
        font=dict(size=13),
    )

    return fig


# ==============================================================
# BACKWARD-COMPATIBLE THIN WRAPPERS
# ==============================================================

def scatter(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Backward-compatible scatter chart wrapper."""
    return create_chart(df, "Scatter", x=x, y=y, color=color)


def line(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Backward-compatible line chart wrapper."""
    return create_chart(df, "Line", x=x, y=y, color=color)


def bar(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Backward-compatible bar chart wrapper."""
    return create_chart(df, "Bar", x=x, y=y, color=color)


def histogram(df: pd.DataFrame, column: str) -> go.Figure:
    """Backward-compatible histogram wrapper."""
    return create_chart(df, "Histogram", x=column)


def box(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Backward-compatible box plot wrapper."""
    return create_chart(df, "Box", x=x, y=y, color=color)


def pie(df: pd.DataFrame, column: str) -> go.Figure:
    """Backward-compatible pie chart wrapper (uses value counts)."""
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "count"]
    return create_chart(counts, "Pie", x=column, y="count")


def heatmap(df: pd.DataFrame) -> go.Figure:
    """Backward-compatible correlation heatmap wrapper."""
    return create_chart(df, "Heatmap", x="_", y=None)


def gauge_chart(value: float, title: str = "Data Quality Score") -> go.Figure:
    """
    Build a gauge chart, used to visualize the Data Quality Score.

    Parameters
    ----------
    value : float
        A score between 0 and 100.
    title : str
        The chart title.

    Returns
    -------
    go.Figure
        A Plotly gauge indicator figure.
    """
    if value >= 90:
        bar_color = "#2ecc71"
    elif value >= 75:
        bar_color = "#3498db"
    elif value >= 50:
        bar_color = "#f39c12"
    else:
        bar_color = "#e74c3c"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": bar_color},
            "steps": [
                {"range": [0, 50], "color": "#fdecea"},
                {"range": [50, 75], "color": "#fef5e7"},
                {"range": [75, 90], "color": "#eaf2fb"},
                {"range": [90, 100], "color": "#eafaf1"},
            ],
        },
    ))

    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=250)

    return fig
