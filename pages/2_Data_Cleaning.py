"""
pages/2_Data_Cleaning.py

Full-featured data cleaning workspace: missing values, duplicates,
rename/delete columns, dtype conversion, outlier detection, encoding,
scaling, plus undo/redo and reset, all tracked in an operation log.
"""

from typing import List

import streamlit as st

from utils.cleaner import (
    CleaningHistory,
    convert_dtype,
    delete_columns,
    detect_outliers_iqr,
    detect_outliers_zscore,
    drop_missing_columns,
    drop_missing_rows,
    fill_missing,
    label_encode,
    one_hot_encode,
    remove_duplicates,
    remove_outliers,
    rename_columns,
    scale_columns,
)
from utils.helpers import categorical_columns, numeric_columns
from utils.style import inject_custom_css

st.set_page_config(page_title="Data Cleaning", layout="wide")
inject_custom_css()

st.title("Data Cleaning")
st.caption("Apply, undo, and track cleaning operations on your dataset.")

if st.session_state.get("df") is None:
    st.warning("Upload a dataset first.")
    st.stop()

if st.session_state.get("cleaning_history") is None:
    st.session_state.cleaning_history = CleaningHistory(st.session_state.df)

history: CleaningHistory = st.session_state.cleaning_history
df = history.current()
st.session_state.df = df


def _commit(new_df, operation_name: str) -> None:
    """Push a new dataset state onto the history and sync session state."""
    history.push(new_df, operation_name)
    st.session_state.df = history.current()
    st.success(f"Applied: {operation_name}")
    st.rerun()


# ==============================================================
# TOP TOOLBAR: UNDO / REDO / RESET
# ==============================================================

toolbar = st.columns([1, 1, 1, 5])

if toolbar[0].button("Undo", disabled=not history.can_undo(), use_container_width=True):
    history.undo()
    st.session_state.df = history.current()
    st.rerun()

if toolbar[1].button("Redo", disabled=not history.can_redo(), use_container_width=True):
    history.redo()
    st.session_state.df = history.current()
    st.rerun()

if toolbar[2].button("Reset Dataset", use_container_width=True):
    history.reset(st.session_state.original_df)
    st.session_state.df = history.current()
    st.rerun()

st.divider()

tabs = st.tabs([
    "Missing Values", "Duplicates", "Rename / Delete", "Data Types",
    "Outliers", "Encoding", "Scaling", "Operation History",
])

# ==============================================================
# MISSING VALUES
# ==============================================================
with tabs[0]:
    st.subheader("Missing Value Handling")

    missing_counts = df.isnull().sum()
    columns_with_missing = missing_counts[missing_counts > 0].index.tolist()

    if not columns_with_missing:
        st.success("No missing values in the current dataset.")
    else:
        target_cols: List[str] = st.multiselect(
            "Columns to fill", options=columns_with_missing, default=columns_with_missing,
        )
        strategy = st.selectbox(
            "Strategy", ["mean", "median", "mode", "custom", "drop rows", "drop columns"],
        )

        custom_value = None
        if strategy == "custom":
            custom_value = st.text_input("Custom fill value")

        if st.button("Apply Missing Value Operation", type="primary"):
            try:
                if strategy == "drop rows":
                    result = drop_missing_rows(df, target_cols or None)
                    _commit(result, "Dropped rows with missing values")
                elif strategy == "drop columns":
                    result = delete_columns(df, target_cols)
                    _commit(result, f"Dropped columns with missing values: {', '.join(target_cols)}")
                else:
                    if not target_cols:
                        st.warning("Select at least one column.")
                    else:
                        result = fill_missing(df, target_cols, strategy, custom_value)
                        _commit(result, f"Filled missing values ({strategy}) in {', '.join(target_cols)}")
            except ValueError as exc:
                st.error(str(exc))

# ==============================================================
# DUPLICATES
# ==============================================================
with tabs[1]:
    st.subheader("Duplicate Removal")

    duplicate_count = int(df.duplicated().sum())
    st.metric("Duplicate Rows", f"{duplicate_count:,}")

    subset_cols = st.multiselect(
        "Consider only these columns (optional)", options=df.columns.tolist(),
    )

    if st.button("Remove Duplicates", type="primary", disabled=duplicate_count == 0):
        result = remove_duplicates(df, subset_cols or None)
        _commit(result, "Removed duplicate rows")

# ==============================================================
# RENAME / DELETE
# ==============================================================
with tabs[2]:
    st.subheader("Rename Columns")

    col_to_rename = st.selectbox("Column to rename", options=df.columns.tolist())
    new_name = st.text_input("New name", value=col_to_rename)

    if st.button("Rename Column", type="primary"):
        if new_name and new_name != col_to_rename:
            result = rename_columns(df, {col_to_rename: new_name})
            _commit(result, f"Renamed '{col_to_rename}' to '{new_name}'")
        else:
            st.warning("Enter a different, non-empty name.")

    st.divider()
    st.subheader("Delete Columns")

    cols_to_delete = st.multiselect("Columns to delete", options=df.columns.tolist())

    if st.button("Delete Selected Columns", type="primary", disabled=not cols_to_delete):
        result = delete_columns(df, cols_to_delete)
        _commit(result, f"Deleted columns: {', '.join(cols_to_delete)}")

# ==============================================================
# DATA TYPES
# ==============================================================
with tabs[3]:
    st.subheader("Data Type Conversion")

    col_to_convert = st.selectbox("Column", options=df.columns.tolist(), key="dtype_col")
    st.caption(f"Current type: `{df[col_to_convert].dtype}`")

    target_dtype = st.selectbox(
        "Convert to", ["int", "float", "string", "category", "datetime", "bool"],
    )

    if st.button("Convert Data Type", type="primary"):
        try:
            result = convert_dtype(df, col_to_convert, target_dtype)
            _commit(result, f"Converted '{col_to_convert}' to {target_dtype}")
        except ValueError as exc:
            st.error(str(exc))

# ==============================================================
# OUTLIERS
# ==============================================================
with tabs[4]:
    st.subheader("Outlier Detection & Removal")

    numeric_cols = numeric_columns(df)

    if not numeric_cols:
        st.info("No numeric columns available for outlier detection.")
    else:
        outlier_col = st.selectbox("Numeric column", options=numeric_cols)
        method = st.radio("Method", ["IQR", "Z-Score"], horizontal=True)

        if method == "IQR":
            mask = detect_outliers_iqr(df, outlier_col)
        else:
            z_threshold = st.slider("Z-score threshold", 1.0, 5.0, 3.0, 0.1)
            mask = detect_outliers_zscore(df, outlier_col, z_threshold)

        st.metric("Outliers Detected", f"{int(mask.sum()):,}")

        if mask.sum() > 0:
            st.dataframe(df[mask].head(20), use_container_width=True)

            if st.button("Remove Detected Outliers", type="primary"):
                method_key = "iqr" if method == "IQR" else "zscore"
                threshold_val = z_threshold if method == "Z-Score" else 3.0
                result = remove_outliers(df, outlier_col, method_key, threshold_val)
                _commit(result, f"Removed outliers in '{outlier_col}' ({method})")

# ==============================================================
# ENCODING
# ==============================================================
with tabs[5]:
    st.subheader("Categorical Encoding")

    cat_cols = categorical_columns(df)

    if not cat_cols:
        st.info("No categorical columns available for encoding.")
    else:
        encode_cols = st.multiselect("Columns to encode", options=cat_cols)
        encode_method = st.radio("Method", ["Label Encoding", "One-Hot Encoding"], horizontal=True)

        if st.button("Apply Encoding", type="primary", disabled=not encode_cols):
            if encode_method == "Label Encoding":
                result, _ = label_encode(df, encode_cols)
                _commit(result, f"Label encoded: {', '.join(encode_cols)}")
            else:
                result = one_hot_encode(df, encode_cols)
                _commit(result, f"One-hot encoded: {', '.join(encode_cols)}")

# ==============================================================
# SCALING
# ==============================================================
with tabs[6]:
    st.subheader("Feature Scaling")

    numeric_cols = numeric_columns(df)

    if not numeric_cols:
        st.info("No numeric columns available for scaling.")
    else:
        scale_cols = st.multiselect("Columns to scale", options=numeric_cols)
        scale_method = st.selectbox("Method", ["standard", "minmax", "robust"])

        if st.button("Apply Scaling", type="primary", disabled=not scale_cols):
            try:
                result = scale_columns(df, scale_cols, scale_method)
                _commit(result, f"Scaled ({scale_method}): {', '.join(scale_cols)}")
            except ValueError as exc:
                st.error(str(exc))

# ==============================================================
# OPERATION HISTORY
# ==============================================================
with tabs[7]:
    st.subheader("Operation History")

    if not history.log:
        st.info("No operations have been applied yet.")
    else:
        for entry in reversed(history.log):
            st.write(f"**{entry['timestamp']}** — {entry['operation']}")

st.divider()
st.subheader("Current Dataset")
st.dataframe(df, use_container_width=True)
