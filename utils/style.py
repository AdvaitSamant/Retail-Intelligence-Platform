"""
style.py

A single shared function that injects minimal, consistent CSS across
every page of the app. Kept separate from helpers.py so that module can
stay free of UI code.
"""

import streamlit as st


def inject_custom_css() -> None:
    """
    Inject a small, consistent CSS block. Call this once near the top of
    every page script (including app.py) since Streamlit runs each page
    as an independent script.
    """
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }
        h1 {
            font-weight: 650;
            letter-spacing: -0.02em;
            font-size: 2rem;
        }
        h2, h3 {
            font-weight: 600;
            letter-spacing: -0.01em;
        }
        [data-testid="stMetric"] {
            background-color: rgba(120, 120, 120, 0.05);
            border: 1px solid rgba(120, 120, 120, 0.14);
            border-radius: 8px;
            padding: 12px 16px 8px 16px;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.8rem;
            opacity: 0.7;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.4rem;
        }
        div[data-testid="stExpander"] {
            border-radius: 8px;
            border: 1px solid rgba(120, 120, 120, 0.14);
        }
        div[data-testid="stTabs"] button {
            font-weight: 500;
        }
        .stButton button, .stDownloadButton button {
            border-radius: 6px;
        }
        hr {
            margin: 1.2rem 0;
            opacity: 0.25;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
