"""
cleaner.py

Data cleaning operations for the Retail Intelligence Platform. Every
function returns a new DataFrame (or an encoder/scaler artifact) rather
than mutating in place, so the calling page can freely chain operations
and support undo/redo via CleaningHistory.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)


# ==============================================================
# DUPLICATES
# ==============================================================

def remove_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Remove duplicate rows from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to clean.
    subset : list of str, optional
        Columns to consider when identifying duplicates. If None, all
        columns are used.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with duplicate rows removed.
    """
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


# ==============================================================
# MISSING VALUES
# ==============================================================

def drop_missing_rows(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Drop rows containing missing values.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to clean.
    columns : list of str, optional
        Only consider missing values in these columns. If None, any
        missing value in any column triggers row removal.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the relevant rows dropped.
    """
    return df.dropna(subset=columns).reset_index(drop=True)


def drop_missing_columns(df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
    """
    Drop columns with missing values.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to clean.
    threshold : float, optional
        If provided, drop columns whose missing-value ratio exceeds this
        threshold (0-1). If None, drop any column containing at least one
        missing value (matches original behaviour).

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the relevant columns dropped.
    """
    if threshold is None:
        return df.dropna(axis=1)

    missing_ratio = df.isnull().mean()
    keep_cols = missing_ratio[missing_ratio <= threshold].index
    return df[keep_cols]


def fill_missing(
    df: pd.DataFrame,
    columns: List[str],
    strategy: str,
    custom_value: Any = None,
) -> pd.DataFrame:
    """
    Fill missing values in the given columns using the specified strategy.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to clean.
    columns : list of str
        Columns to fill.
    strategy : str
        One of "mean", "median", "mode", or "custom".
    custom_value : Any, optional
        The value to use when strategy is "custom".

    Returns
    -------
    pd.DataFrame
        A new DataFrame with missing values filled.

    Raises
    ------
    ValueError
        If an unsupported strategy is given, or mean/median is requested
        on a non-numeric column.
    """
    result = df.copy()

    for col in columns:
        if col not in result.columns:
            continue

        if strategy == "mean":
            if not pd.api.types.is_numeric_dtype(result[col]):
                raise ValueError(f"Cannot apply mean fill to non-numeric column '{col}'.")
            result[col] = result[col].fillna(result[col].mean())

        elif strategy == "median":
            if not pd.api.types.is_numeric_dtype(result[col]):
                raise ValueError(f"Cannot apply median fill to non-numeric column '{col}'.")
            result[col] = result[col].fillna(result[col].median())

        elif strategy == "mode":
            mode_values = result[col].mode()
            if not mode_values.empty:
                result[col] = result[col].fillna(mode_values.iloc[0])

        elif strategy == "custom":
            result[col] = result[col].fillna(custom_value)

        else:
            raise ValueError(f"Unsupported fill strategy: '{strategy}'.")

    return result


def fill_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in all numeric columns using the column mean."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    return fill_missing(df, numeric_cols, "mean") if numeric_cols else df.copy()


def fill_median(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in all numeric columns using the column median."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    return fill_missing(df, numeric_cols, "median") if numeric_cols else df.copy()


def fill_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values in all columns using the column mode."""
    return fill_missing(df, df.columns.tolist(), "mode")


# ==============================================================
# COLUMN OPERATIONS
# ==============================================================

def rename_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """
    Rename one or more columns.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to modify.
    mapping : dict
        Mapping of old column name -> new column name.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with columns renamed.
    """
    return df.rename(columns=mapping)


def rename_column(df: pd.DataFrame, old_name: str, new_name: str) -> pd.DataFrame:
    """Rename a single column (kept for backward compatibility)."""
    return rename_columns(df, {old_name: new_name})


def delete_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Delete the given columns from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to modify.
    columns : list of str
        Columns to remove.

    Returns
    -------
    pd.DataFrame
        A new DataFrame without the given columns.
    """
    existing = [col for col in columns if col in df.columns]
    return df.drop(columns=existing)


def convert_dtype(df: pd.DataFrame, column: str, dtype: str) -> pd.DataFrame:
    """
    Convert a column to a new data type.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to modify.
    column : str
        Column to convert.
    dtype : str
        One of "int", "float", "string", "category", "datetime", "bool".

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the column converted.

    Raises
    ------
    ValueError
        If the dtype is unsupported or the conversion fails.
    """
    result = df.copy()

    try:
        if dtype == "int":
            result[column] = pd.to_numeric(result[column], errors="coerce").astype("Int64")
        elif dtype == "float":
            result[column] = pd.to_numeric(result[column], errors="coerce").astype("float64")
        elif dtype == "string":
            result[column] = result[column].astype(str)
        elif dtype == "category":
            result[column] = result[column].astype("category")
        elif dtype == "datetime":
            result[column] = pd.to_datetime(result[column], errors="coerce", format="mixed")
        elif dtype == "bool":
            result[column] = result[column].astype(bool)
        else:
            raise ValueError(f"Unsupported target dtype: '{dtype}'.")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not convert column '{column}' to '{dtype}': {exc}") from exc

    return result


# Backward-compatible alias
change_dtype = convert_dtype


# ==============================================================
# OUTLIER DETECTION
# ==============================================================

def detect_outliers_iqr(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Detect outliers in a numeric column using the IQR method.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.
    column : str
        The numeric column to check.

    Returns
    -------
    pd.Series
        Boolean mask, True where the value is an outlier.
    """
    series = df[column]
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return (series < lower) | (series > upper)


def detect_outliers_zscore(df: pd.DataFrame, column: str, threshold: float = 3.0) -> pd.Series:
    """
    Detect outliers in a numeric column using the Z-score method.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to inspect.
    column : str
        The numeric column to check.
    threshold : float
        Absolute Z-score above which a value is considered an outlier.

    Returns
    -------
    pd.Series
        Boolean mask, True where the value is an outlier.
    """
    series = df[column]
    mean, std = series.mean(), series.std()

    if std == 0 or pd.isna(std):
        return pd.Series(False, index=series.index)

    z_scores = (series - mean).abs() / std
    return z_scores > threshold


def remove_outliers(df: pd.DataFrame, column: str, method: str = "iqr", threshold: float = 3.0) -> pd.DataFrame:
    """
    Remove rows identified as outliers in the given column.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to clean.
    column : str
        Numeric column to check for outliers.
    method : str
        Either "iqr" or "zscore".
    threshold : float
        Z-score threshold, used only when method is "zscore".

    Returns
    -------
    pd.DataFrame
        A new DataFrame with outlier rows removed.

    Raises
    ------
    ValueError
        If an unsupported method is given.
    """
    if method == "iqr":
        mask = detect_outliers_iqr(df, column)
    elif method == "zscore":
        mask = detect_outliers_zscore(df, column, threshold)
    else:
        raise ValueError(f"Unsupported outlier detection method: '{method}'.")

    return df[~mask].reset_index(drop=True)


# ==============================================================
# ENCODING
# ==============================================================

def label_encode(df: pd.DataFrame, columns: List[str]) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Apply label encoding to the given categorical columns.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to modify.
    columns : list of str
        Columns to encode.

    Returns
    -------
    Tuple[pd.DataFrame, dict]
        The encoded DataFrame, and a dict of fitted LabelEncoder objects
        keyed by column name (useful for inverse-transforming later).
    """
    result = df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    for col in columns:
        encoder = LabelEncoder()
        result[col] = encoder.fit_transform(result[col].astype(str))
        encoders[col] = encoder

    return result, encoders


def one_hot_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Apply one-hot encoding to the given categorical columns.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to modify.
    columns : list of str
        Columns to one-hot encode.

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the original columns replaced by dummy
        indicator columns.
    """
    return pd.get_dummies(df, columns=columns)


# ==============================================================
# SCALING
# ==============================================================

def scale_columns(df: pd.DataFrame, columns: List[str], method: str = "standard") -> pd.DataFrame:
    """
    Scale numeric columns using the given scaling method.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to modify.
    columns : list of str
        Numeric columns to scale.
    method : str
        One of "standard", "minmax", or "robust".

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the given columns scaled.

    Raises
    ------
    ValueError
        If an unsupported method is given.
    """
    result = df.copy()

    scaler_map = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }

    if method not in scaler_map:
        raise ValueError(f"Unsupported scaling method: '{method}'.")

    scaler = scaler_map[method]()
    result[columns] = scaler.fit_transform(result[columns])

    return result


# ==============================================================
# CLEANING HISTORY (UNDO / REDO) -- Feature 9
# ==============================================================

class CleaningHistory:
    """
    Tracks a stack of DataFrame snapshots so cleaning operations on the
    Data Cleaning page can be undone and redone. Designed to be stored as
    a single object inside st.session_state.
    """

    def __init__(self, initial_df: pd.DataFrame):
        """
        Parameters
        ----------
        initial_df : pd.DataFrame
            The dataset state to seed the history with.
        """
        self._undo_stack: List[pd.DataFrame] = [initial_df.copy()]
        self._redo_stack: List[pd.DataFrame] = []
        self.log: List[Dict[str, str]] = []

    def push(self, new_df: pd.DataFrame, operation_name: str) -> None:
        """
        Record a new state after an operation is applied.

        Parameters
        ----------
        new_df : pd.DataFrame
            The dataset state after the operation.
        operation_name : str
            A short, human-readable description (e.g. "Removed duplicates").
        """
        self._undo_stack.append(new_df.copy())
        self._redo_stack.clear()
        self.log.append({
            "operation": operation_name,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    def current(self) -> pd.DataFrame:
        """Return the current (most recent) DataFrame state."""
        return self._undo_stack[-1]

    def undo(self) -> Optional[pd.DataFrame]:
        """
        Revert to the previous state, if one exists.

        Returns
        -------
        pd.DataFrame or None
            The previous state, or None if there is nothing to undo.
        """
        if len(self._undo_stack) <= 1:
            return None

        self._redo_stack.append(self._undo_stack.pop())

        if self.log:
            self.log.append({
                "operation": f"Undo: {self.log[-1]['operation']}",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })

        return self.current()

    def redo(self) -> Optional[pd.DataFrame]:
        """
        Re-apply the most recently undone state, if one exists.

        Returns
        -------
        pd.DataFrame or None
            The re-applied state, or None if there is nothing to redo.
        """
        if not self._redo_stack:
            return None

        restored = self._redo_stack.pop()
        self._undo_stack.append(restored)
        self.log.append({
            "operation": "Redo",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

        return self.current()

    def can_undo(self) -> bool:
        """Whether an undo operation is currently available."""
        return len(self._undo_stack) > 1

    def can_redo(self) -> bool:
        """Whether a redo operation is currently available."""
        return len(self._redo_stack) > 0

    def reset(self, original_df: pd.DataFrame) -> None:
        """
        Reset the history back to a single original state, discarding all
        cleaning operations.

        Parameters
        ----------
        original_df : pd.DataFrame
            The dataset state to reset to.
        """
        self._undo_stack = [original_df.copy()]
        self._redo_stack.clear()
        self.log.append({
            "operation": "Reset dataset to original",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
