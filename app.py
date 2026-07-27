"""
app.py

Entry point for the Retail Intelligence Platform. Sets up global page
configuration, shared session state, and the landing page overview.
"""

import streamlit as st

from utils.helpers import calculate_data_quality_score
from utils.statistics import dataset_info
from utils.style import inject_custom_css

# -------------------------------------
# Page Configuration
# -------------------------------------
st.set_page_config(
    page_title="Retail Intelligence Platform",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# -------------------------------------
# Initialize Session State
# -------------------------------------
if "df" not in st.session_state:
    st.session_state.df = None

if "original_df" not in st.session_state:
    st.session_state.original_df = None

if "cleaning_history" not in st.session_state:
    st.session_state.cleaning_history = None

if "filters" not in st.session_state:
    st.session_state.filters = {"categorical": {}, "numeric": {}, "datetime": {}, "search": ""}

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------------
# Sidebar
# -------------------------------------
with st.sidebar:
    st.title("Retail Intelligence Platform")
    st.caption("Upload, clean, analyze, and visualize data.")

# -------------------------------------
# Main Page
# -------------------------------------
st.title("Retail Intelligence Platform")
st.caption("Upload a dataset and use the pages in the sidebar to clean, analyze, and visualize it.")

st.divider()
st.subheader("Dataset Status")

if st.session_state.df is None:
    st.info("No dataset has been uploaded yet. Go to **Upload** to get started.")

else:
    df = st.session_state.df
    info = dataset_info(df)
    quality = calculate_data_quality_score(df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{info['rows']:,}")
    c2.metric("Columns", info["columns"])
    c3.metric("Missing Values", f"{info['missing_values']:,}")
    c4.metric("Quality Score", f"{quality['score']}/100")

    st.success("Dataset loaded and ready.")

    with st.expander("Preview"):
        st.dataframe(df.head(), use_container_width=True)

st.divider()
st.caption("Retail Intelligence Platform")
