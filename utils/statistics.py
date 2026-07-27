"""
statistics.py

Descriptive and inferential statistics helpers for the Data Analysis and
Dashboard pages.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


# ==============================================================
# EXISTING SUMMARY HELPERS
# ==============================================================

def dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute high-level dataset metrics used in KPI cards.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to summarize.

    Returns
    -------
    dict
        Rows, columns, missing values, duplicate rows, and memory usage (MB).
    """
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2),
            2,
        ),
    }


def numerical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return `df.describe()` across all columns (numeric and categorical)."""
    return df.describe(include="all")


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation matrix for numeric columns."""
    return df.corr(numeric_only=True)


def missing_values(df: pd.DataFrame) -> pd.Series:
    """Return the count of missing values per column, sorted descending."""
    return df.isnull().sum().sort_values(ascending=False)


def data_types(df: pd.DataFrame) -> pd.Series:
    """Return the dtype of every column."""
    return df.dtypes


# ==============================================================
# EXTENDED STATISTICS (Feature 3)
# ==============================================================

def unique_values(df: pd.DataFrame) -> pd.Series:
    """Return the number of unique (non-null) values per column."""
    return df.nunique(dropna=True)


def skewness(df: pd.DataFrame) -> pd.Series:
    """Return skewness for numeric columns (measure of asymmetry)."""
    numeric_df = df.select_dtypes(include="number")
    return numeric_df.skew(numeric_only=True)


def kurtosis(df: pd.DataFrame) -> pd.Series:
    """Return kurtosis for numeric columns (measure of tail heaviness)."""
    numeric_df = df.select_dtypes(include="number")
    return numeric_df.kurtosis(numeric_only=True)


def variance(df: pd.DataFrame) -> pd.Series:
    """Return variance for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    return numeric_df.var(numeric_only=True)


def std_dev(df: pd.DataFrame) -> pd.Series:
    """Return standard deviation for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    return numeric_df.std(numeric_only=True)


def median_values(df: pd.DataFrame) -> pd.Series:
    """Return the median for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    return numeric_df.median(numeric_only=True)


def mode_values(df: pd.DataFrame) -> pd.Series:
    """Return the first mode value for every column."""
    modes = {}

    for col in df.columns:
        mode_series = df[col].mode()
        modes[col] = mode_series.iloc[0] if not mode_series.empty else None

    return pd.Series(modes, name="Mode")


def memory_usage_by_column(df: pd.DataFrame) -> pd.Series:
    """Return memory usage per column in kilobytes."""
    return (df.memory_usage(deep=True, index=False) / 1024).round(2)


def distribution_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a single table combining skewness, kurtosis, variance, standard
    deviation, and median for every numeric column -- used on the Data
    Analysis page's "Distribution" tab.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to summarize.

    Returns
    -------
    pd.DataFrame
        Rows indexed by column name, with one column per statistic.
    """
    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return pd.DataFrame()

    return pd.DataFrame({
        "Skewness": skewness(df),
        "Kurtosis": kurtosis(df),
        "Variance": variance(df),
        "Std Dev": std_dev(df),
        "Median": median_values(df),
    }).round(4)


def dataset_overview(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Build a consolidated overview dictionary for the Data Analysis page's
    "Overview" tab and summary cards.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to summarize.

    Returns
    -------
    dict
        Combined dataset-level metrics.
    """
    info = dataset_info(df)
    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(exclude="number").columns

    return {
        **info,
        "numeric_columns": len(numeric_cols),
        "categorical_columns": len(categorical_cols),
        "missing_percentage": round(
            (info["missing_values"] / (df.shape[0] * df.shape[1])) * 100, 2
        ) if df.shape[0] * df.shape[1] else 0.0,
        "duplicate_percentage": round(
            (info["duplicate_rows"] / df.shape[0]) * 100, 2
        ) if df.shape[0] else 0.0,
    }
