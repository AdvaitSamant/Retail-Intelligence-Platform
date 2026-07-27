"""
pages/1_Upload.py

Dataset upload page: upload a CSV/Excel file, or load a built-in sample
dataset to explore the platform right away.
"""

import streamlit as st

from utils.cleaner import CleaningHistory
from utils.helpers import calculate_data_quality_score
from utils.loader import SAMPLE_DATASETS, load_file, load_sample_dataset
from utils.statistics import dataset_info
from utils.style import inject_custom_css

st.set_page_config(page_title="Upload", layout="wide")
inject_custom_css()

st.title("Upload Dataset")
st.caption("Bring your own file, or start with a sample dataset.")


def _activate_dataset(df) -> None:
    """Store a newly loaded dataset in session state and reset dependent state."""
    st.session_state.df = df
    st.session_state.original_df = df.copy()
    st.session_state.cleaning_history = CleaningHistory(df)
    st.session_state.filters = {"categorical": {}, "numeric": {}, "datetime": {}, "search": ""}
    st.session_state.chat_history = []


source = st.radio("Data source", ["Upload a file", "Use a sample dataset"], horizontal=True)

if source == "Upload a file":
    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file", type=["csv", "xlsx", "xls"],
    )

    if uploaded_file is not None:
        try:
            df = load_file(uploaded_file)
        except ValueError as exc:
            st.error(f"Could not load file: {exc}")
            st.stop()
        except Exception as exc:  # noqa: BLE001 -- surface parser failures to the user
            st.error(f"An unexpected error occurred while reading the file: {exc}")
            st.stop()

        if df is None or df.empty:
            st.warning("The uploaded file appears to be empty.")
            st.stop()

        _activate_dataset(df)
        st.success(f"'{uploaded_file.name}' uploaded successfully.")

else:
    sample_name = st.selectbox("Choose a sample dataset", SAMPLE_DATASETS)

    if st.button("Load Sample Dataset", type="primary"):
        df = load_sample_dataset(sample_name)
        _activate_dataset(df)
        st.success(f"'{sample_name}' sample dataset loaded.")

# ==============================================================
# SNAPSHOT
# ==============================================================

if st.session_state.get("df") is not None:
    df = st.session_state.df
    info = dataset_info(df)
    quality = calculate_data_quality_score(df)

    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{info['rows']:,}")
    c2.metric("Columns", info["columns"])
    c3.metric("Missing Values", f"{info['missing_values']:,}")
    c4.metric("Quality Score", f"{quality['score']}/100")

    st.divider()
    st.subheader("Preview")
    st.dataframe(df.head(15), use_container_width=True)

    st.info("Continue to **Data Cleaning** or **Dashboard** in the sidebar.")

else:
    st.info("No dataset loaded yet.")
