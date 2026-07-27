"""
insights.py

Automated insight generation for the Dashboard page. Every insight is
returned as a plain Python dict so it can be rendered as a card, bullet,
or fed into the PDF report generator without any Streamlit dependency.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def _numeric_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include="number").columns.tolist()


def _categorical_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(exclude=["number", "datetime"]).columns.tolist()


def _datetime_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include="datetime").columns.tolist()


def insight_highest_value(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Identify the numeric column/row containing the single highest value."""
    numeric_cols = _numeric_columns(df)

    if not numeric_cols:
        return None

    maxes = df[numeric_cols].max()
    top_col = maxes.idxmax()

    return {
        "title": "Highest Value",
        "value": f"{maxes[top_col]:,.2f}",
        "description": f"The highest value overall is in column '{top_col}'.",
    }


def insight_lowest_value(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Identify the numeric column/row containing the single lowest value."""
    numeric_cols = _numeric_columns(df)

    if not numeric_cols:
        return None

    mins = df[numeric_cols].min()
    bottom_col = mins.idxmin()

    return {
        "title": "Lowest Value",
        "value": f"{mins[bottom_col]:,.2f}",
        "description": f"The lowest value overall is in column '{bottom_col}'.",
    }


def insight_most_frequent_category(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Find the most frequently occurring category across categorical columns."""
    categorical_cols = _categorical_columns(df)

    if not categorical_cols:
        return None

    best_col, best_value, best_count = None, None, -1

    for col in categorical_cols:
        counts = df[col].value_counts()

        if not counts.empty and counts.iloc[0] > best_count:
            best_col, best_value, best_count = col, counts.index[0], counts.iloc[0]

    if best_col is None:
        return None

    return {
        "title": "Most Frequent Category",
        "value": str(best_value),
        "description": f"'{best_value}' appears {best_count:,} times in column '{best_col}'.",
    }


def insight_strongest_correlation(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Find the strongest (positive or negative) pairwise correlation between numeric columns."""
    numeric_cols = _numeric_columns(df)

    if len(numeric_cols) < 2:
        return None

    corr = df[numeric_cols].corr(numeric_only=True).abs()
    np.fill_diagonal(corr.values, 0)

    if corr.empty or corr.values.max() == 0:
        return None

    max_idx = np.unravel_index(np.argmax(corr.values), corr.shape)
    col_a, col_b = corr.index[max_idx[0]], corr.columns[max_idx[1]]
    actual_corr = df[[col_a, col_b]].corr(numeric_only=True).iloc[0, 1]

    direction = "positive" if actual_corr > 0 else "negative"

    return {
        "title": "Strongest Correlation",
        "value": f"{actual_corr:.2f}",
        "description": f"'{col_a}' and '{col_b}' show the strongest {direction} correlation.",
    }


def insight_missing_percentage(df: pd.DataFrame) -> Dict[str, Any]:
    """Report the overall percentage of missing values in the dataset."""
    total_cells = df.shape[0] * df.shape[1]
    missing = df.isnull().sum().sum()
    pct = round((missing / total_cells) * 100, 2) if total_cells else 0.0

    return {
        "title": "Missing Data",
        "value": f"{pct}%",
        "description": f"{missing:,} cells ({pct}%) are missing across the dataset.",
    }


def insight_outlier_count(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Count total outlier values across numeric columns using the IQR method."""
    numeric_cols = _numeric_columns(df)

    if not numeric_cols:
        return None

    total_outliers = 0

    for col in numeric_cols:
        series = df[col].dropna()

        if len(series) < 4:
            continue

        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        total_outliers += int(((series < lower) | (series > upper)).sum())

    return {
        "title": "Outlier Count",
        "value": f"{total_outliers:,}",
        "description": f"{total_outliers:,} values across numeric columns fall outside the IQR bounds.",
    }


def insight_average_median(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Report the average of column means and medians, giving a sense of central tendency."""
    numeric_cols = _numeric_columns(df)

    if not numeric_cols:
        return None

    mean_of_means = df[numeric_cols].mean(numeric_only=True).mean()
    mean_of_medians = df[numeric_cols].median(numeric_only=True).mean()

    return {
        "title": "Average vs Median",
        "value": f"{mean_of_means:,.2f} / {mean_of_medians:,.2f}",
        "description": "Average of column means vs. average of column medians (large gaps suggest skew).",
    }


def insight_trend(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Detect a simple upward/downward trend for the first numeric column
    against the first datetime column, using the sign of a linear fit.
    """
    datetime_cols = _datetime_columns(df)
    numeric_cols = _numeric_columns(df)

    if not datetime_cols or not numeric_cols:
        return None

    date_col, value_col = datetime_cols[0], numeric_cols[0]
    subset = df[[date_col, value_col]].dropna().sort_values(date_col)

    if len(subset) < 3:
        return None

    x = np.arange(len(subset))
    y = subset[value_col].to_numpy()
    slope = np.polyfit(x, y, 1)[0]

    direction = "upward" if slope > 0 else "downward" if slope < 0 else "flat"

    return {
        "title": "Trend Detected",
        "value": direction.capitalize(),
        "description": f"'{value_col}' shows a {direction} trend over '{date_col}'.",
    }


def generate_insights(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Generate the full set of automated insights for a dataset.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to analyze.

    Returns
    -------
    List[dict]
        Each dict has "title", "value", and "description" keys. Insights
        that don't apply to the dataset (e.g. correlation with < 2 numeric
        columns) are silently omitted.
    """
    if df is None or df.empty:
        return []

    candidate_insights = [
        insight_highest_value(df),
        insight_lowest_value(df),
        insight_most_frequent_category(df),
        insight_strongest_correlation(df),
        insight_missing_percentage(df),
        insight_outlier_count(df),
        insight_average_median(df),
        insight_trend(df),
    ]

    return [insight for insight in candidate_insights if insight is not None]
