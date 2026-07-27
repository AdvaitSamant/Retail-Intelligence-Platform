"""
helpers.py

Shared, low-level utility functions used across the Retail Intelligence
Platform. This module intentionally contains no Streamlit UI code -- it
is pure data/logic so it can be reused and unit tested independently.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd


# ==============================================================
# COLUMN TYPE HELPERS
# ==============================================================

def numeric_columns(df: pd.DataFrame) -> List[str]:
    """
    Return the list of numeric column names in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.

    Returns
    -------
    List[str]
        Names of columns with a numeric dtype.
    """
    return df.select_dtypes(include="number").columns.tolist()


def categorical_columns(df: pd.DataFrame) -> List[str]:
    """
    Return the list of categorical (non-numeric, non-datetime) column names.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.

    Returns
    -------
    List[str]
        Names of columns treated as categorical.
    """
    non_numeric = df.select_dtypes(exclude="number").columns
    non_datetime = df[non_numeric].select_dtypes(exclude="datetime").columns
    return non_datetime.tolist()


def datetime_columns(df: pd.DataFrame) -> List[str]:
    """
    Return the list of datetime column names, including columns that can
    be safely parsed as dates but are currently stored as strings.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.

    Returns
    -------
    List[str]
        Names of columns with a datetime dtype.
    """
    return df.select_dtypes(include="datetime").columns.tolist()


def all_columns(df: pd.DataFrame) -> List[str]:
    """
    Return every column name in the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.

    Returns
    -------
    List[str]
        All column names, in original order.
    """
    return df.columns.tolist()


def detect_potential_date_columns(df: pd.DataFrame, sample_size: int = 50) -> List[str]:
    """
    Heuristically detect string columns that likely contain dates, even if
    they were not parsed as datetime on load. Useful for the global date
    filter in Feature 5.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.
    sample_size : int
        Number of non-null values to sample per column for the check.

    Returns
    -------
    List[str]
        Names of columns that appear to hold date-like values.
    """
    candidates: List[str] = []

    for col in categorical_columns(df):
        sample = df[col].dropna().head(sample_size)

        if sample.empty:
            continue

        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            success_ratio = parsed.notna().mean()

            if success_ratio > 0.8:
                candidates.append(col)
        except (ValueError, TypeError):
            continue

    return candidates


# ==============================================================
# FORMATTING HELPERS
# ==============================================================

def format_number(value: Union[int, float]) -> str:
    """
    Format a number with thousands separators for display in KPI cards.

    Parameters
    ----------
    value : int or float
        The number to format.

    Returns
    -------
    str
        A human-readable, comma-separated representation.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"

    if isinstance(value, (int, np.integer)):
        return f"{value:,}"

    return f"{value:,.2f}"


def format_bytes_to_mb(num_bytes: Union[int, float]) -> float:
    """
    Convert a byte count into megabytes, rounded to 2 decimal places.

    Parameters
    ----------
    num_bytes : int or float
        Raw byte count, typically from `df.memory_usage(deep=True).sum()`.

    Returns
    -------
    float
        Value in megabytes.
    """
    return round(num_bytes / (1024 ** 2), 2)


def format_percentage(value: float, decimals: int = 1) -> str:
    """
    Format a ratio (0-1) or raw percentage value as a percentage string.

    Parameters
    ----------
    value : float
        The value to format. Assumed to already be on a 0-100 scale.
    decimals : int
        Number of decimal places to show.

    Returns
    -------
    str
        A formatted percentage string, e.g. "12.3%".
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"

    return f"{value:.{decimals}f}%"


# ==============================================================
# GLOBAL FILTER HELPERS (Feature 5)
# ==============================================================

def build_filter_config(df: pd.DataFrame, max_categorical_options: int = 200) -> Dict[str, Any]:
    """
    Inspect a DataFrame and build a configuration dictionary describing
    which filter widgets should be shown for each column. This drives the
    sidebar global filters so every page shares the same filtering logic.

    Parameters
    ----------
    df : pd.DataFrame
        The full, unfiltered dataset.
    max_categorical_options : int
        Columns with more unique values than this are skipped as
        categorical filters (too many options to be usable in a dropdown).

    Returns
    -------
    Dict[str, Any]
        A dictionary keyed by column name, describing filter type and
        available options/range for that column.
    """
    config: Dict[str, Any] = {
        "categorical": {},
        "numeric": {},
        "datetime": {},
    }

    for col in categorical_columns(df):
        unique_count = df[col].nunique(dropna=True)

        if 0 < unique_count <= max_categorical_options:
            config["categorical"][col] = sorted(
                df[col].dropna().unique().tolist(), key=str
            )

    for col in numeric_columns(df):
        col_min = df[col].min()
        col_max = df[col].max()

        if pd.notna(col_min) and pd.notna(col_max):
            config["numeric"][col] = (float(col_min), float(col_max))

    for col in datetime_columns(df):
        col_min = df[col].min()
        col_max = df[col].max()

        if pd.notna(col_min) and pd.notna(col_max):
            config["datetime"][col] = (col_min, col_max)

    return config


def apply_filters(
    df: pd.DataFrame,
    categorical_filters: Optional[Dict[str, List[Any]]] = None,
    numeric_filters: Optional[Dict[str, tuple]] = None,
    datetime_filters: Optional[Dict[str, tuple]] = None,
    search_term: Optional[str] = None,
) -> pd.DataFrame:
    """
    Apply a combined set of global filters to a DataFrame. All filters are
    combined with logical AND. Any filter argument left as None or empty
    is skipped.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to filter.
    categorical_filters : dict, optional
        Mapping of column name -> list of allowed values.
    numeric_filters : dict, optional
        Mapping of column name -> (min, max) tuple.
    datetime_filters : dict, optional
        Mapping of column name -> (start, end) tuple.
    search_term : str, optional
        A free-text search applied across all string columns.

    Returns
    -------
    pd.DataFrame
        The filtered dataset. Returns a copy, never mutates the input.
    """
    filtered = df.copy()

    if categorical_filters:
        for col, allowed_values in categorical_filters.items():
            if col in filtered.columns and allowed_values:
                filtered = filtered[filtered[col].isin(allowed_values)]

    if numeric_filters:
        for col, (low, high) in numeric_filters.items():
            if col in filtered.columns:
                filtered = filtered[
                    (filtered[col] >= low) & (filtered[col] <= high)
                ]

    if datetime_filters:
        for col, (start, end) in datetime_filters.items():
            if col in filtered.columns:
                filtered = filtered[
                    (filtered[col] >= start) & (filtered[col] <= end)
                ]

    if search_term:
        text_cols = categorical_columns(filtered)

        if text_cols:
            mask = np.column_stack([
                filtered[col].astype(str).str.contains(
                    search_term, case=False, na=False, regex=False
                )
                for col in text_cols
            ]).any(axis=1)

            filtered = filtered[mask]

    return filtered


# ==============================================================
# DATA QUALITY SCORE (Feature 7)
# ==============================================================

def calculate_data_quality_score(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute an overall data quality score (0-100) for a dataset based on
    missing values, duplicate rows, outlier prevalence, invalid/mixed
    data types, and constant (zero-variance) columns.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to score.

    Returns
    -------
    Dict[str, Any]
        Dictionary with the overall "score" (float, 0-100) and a
        "breakdown" dict showing the penalty contribution of each factor,
        so the UI can explain the score to the user.
    """
    if df is None or df.empty:
        return {"score": 0.0, "breakdown": {}}

    total_cells = df.shape[0] * df.shape[1]

    # Missing values penalty (up to 30 points)
    missing_ratio = df.isnull().sum().sum() / total_cells if total_cells else 0
    missing_penalty = min(missing_ratio * 100, 30.0)

    # Duplicate rows penalty (up to 20 points)
    duplicate_ratio = df.duplicated().sum() / df.shape[0] if df.shape[0] else 0
    duplicate_penalty = min(duplicate_ratio * 100, 20.0)

    # Outlier penalty (up to 20 points), based on IQR method across numeric columns
    outlier_penalty = 0.0
    numeric_cols = numeric_columns(df)

    if numeric_cols:
        outlier_ratios = []

        for col in numeric_cols:
            series = df[col].dropna()

            if len(series) < 4:
                continue

            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1

            if iqr == 0:
                continue

            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_count = ((series < lower) | (series > upper)).sum()
            outlier_ratios.append(outlier_count / len(series))

        if outlier_ratios:
            avg_outlier_ratio = float(np.mean(outlier_ratios))
            outlier_penalty = min(avg_outlier_ratio * 100, 20.0)

    # Constant column penalty (up to 15 points)
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]
    constant_penalty = min(
        (len(constant_cols) / df.shape[1]) * 100, 15.0
    ) if df.shape[1] else 0.0

    # Invalid / mixed dtype penalty (up to 15 points) -- object columns that
    # are actually mostly numeric or mostly date-like but stored as text
    mixed_type_cols = 0

    for col in categorical_columns(df):
        sample = df[col].dropna()

        if sample.empty:
            continue

        numeric_parse_ratio = pd.to_numeric(sample, errors="coerce").notna().mean()

        if 0.5 < numeric_parse_ratio < 1.0:
            mixed_type_cols += 1

    mixed_type_penalty = min(
        (mixed_type_cols / df.shape[1]) * 100, 15.0
    ) if df.shape[1] else 0.0

    total_penalty = (
        missing_penalty
        + duplicate_penalty
        + outlier_penalty
        + constant_penalty
        + mixed_type_penalty
    )

    score = max(0.0, round(100 - total_penalty, 1))

    breakdown = {
        "Missing Values": round(missing_penalty, 1),
        "Duplicate Rows": round(duplicate_penalty, 1),
        "Outliers": round(outlier_penalty, 1),
        "Constant Columns": round(constant_penalty, 1),
        "Mixed/Invalid Types": round(mixed_type_penalty, 1),
    }

    return {"score": score, "breakdown": breakdown}


def quality_score_label(score: float) -> str:
    """
    Translate a numeric quality score into a short qualitative label.

    Parameters
    ----------
    score : float
        A data quality score between 0 and 100.

    Returns
    -------
    str
        One of "Excellent", "Good", "Fair", or "Poor".
    """
    if score >= 90:
        return "Excellent"
    elif score >= 75:
        return "Good"
    elif score >= 50:
        return "Fair"
    else:
        return "Poor"
