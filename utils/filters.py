"""
filters.py

Renders the global sidebar filters (Feature 5) and applies them to the
active dataset. This is the one module allowed to mix Streamlit UI code
with data logic, since the filter widgets must be identical and shared
across every page.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from utils.helpers import apply_filters, build_filter_config


def render_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Render sidebar filter widgets for the given dataset and return the
    filtered result. Filter selections are persisted in
    `st.session_state.filters` so they stay applied while navigating
    between pages.

    Parameters
    ----------
    df : pd.DataFrame
        The full, unfiltered dataset currently in session state.

    Returns
    -------
    pd.DataFrame
        The dataset after applying every active filter.
    """
    if df is None or df.empty:
        return df

    if "filters" not in st.session_state:
        st.session_state.filters = {
            "categorical": {},
            "numeric": {},
            "datetime": {},
            "search": "",
        }

    config = build_filter_config(df)

    with st.sidebar:
        st.markdown("#### Global Filters")

        search_term: Optional[str] = st.text_input(
            "Search",
            value=st.session_state.filters.get("search", ""),
            placeholder="Search across text columns...",
            key="global_search_input",
        )
        st.session_state.filters["search"] = search_term

        if config["categorical"]:
            with st.expander("Categorical Filters", expanded=False):
                for col, options in config["categorical"].items():
                    selected = st.multiselect(
                        col,
                        options=options,
                        default=st.session_state.filters["categorical"].get(col, []),
                        key=f"filter_cat_{col}",
                    )
                    if selected:
                        st.session_state.filters["categorical"][col] = selected
                    else:
                        st.session_state.filters["categorical"].pop(col, None)

        if config["numeric"]:
            with st.expander("Numeric Range Filters", expanded=False):
                for col, (col_min, col_max) in config["numeric"].items():
                    if col_min == col_max:
                        continue

                    default_range = st.session_state.filters["numeric"].get(col, (col_min, col_max))
                    selected_range = st.slider(
                        col,
                        min_value=float(col_min),
                        max_value=float(col_max),
                        value=(float(default_range[0]), float(default_range[1])),
                        key=f"filter_num_{col}",
                    )

                    if selected_range != (col_min, col_max):
                        st.session_state.filters["numeric"][col] = selected_range
                    else:
                        st.session_state.filters["numeric"].pop(col, None)

        if config["datetime"]:
            with st.expander("Date Filters", expanded=False):
                for col, (col_min, col_max) in config["datetime"].items():
                    default_range = st.session_state.filters["datetime"].get(
                        col, (col_min.date(), col_max.date())
                    )
                    selected_range = st.date_input(
                        col,
                        value=default_range,
                        min_value=col_min.date(),
                        max_value=col_max.date(),
                        key=f"filter_date_{col}",
                    )

                    if isinstance(selected_range, tuple) and len(selected_range) == 2:
                        start = pd.Timestamp(selected_range[0])
                        end = pd.Timestamp(selected_range[1])
                        st.session_state.filters["datetime"][col] = (start, end)

        if st.button("Clear All Filters", use_container_width=True):
            st.session_state.filters = {
                "categorical": {}, "numeric": {}, "datetime": {}, "search": "",
            }
            st.rerun()

    return apply_filters(
        df,
        categorical_filters=st.session_state.filters["categorical"],
        numeric_filters=st.session_state.filters["numeric"],
        datetime_filters=st.session_state.filters["datetime"],
        search_term=st.session_state.filters["search"],
    )


def active_filter_count() -> int:
    """
    Return the number of currently active filters, used to show a badge
    in the UI (e.g. "3 filters active").

    Returns
    -------
    int
        Count of active categorical, numeric, and datetime filters, plus
        1 if a search term is set.
    """
    if "filters" not in st.session_state:
        return 0

    filters = st.session_state.filters
    count = len(filters.get("categorical", {})) + len(filters.get("numeric", {})) + len(filters.get("datetime", {}))

    if filters.get("search"):
        count += 1

    return count
