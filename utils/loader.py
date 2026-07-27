"""
loader.py

Dataset loading: from an uploaded file, or from a small set of built-in
sample datasets so the app can be explored without a file on hand.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

SAMPLE_DATASETS: List[str] = ["Retail Sales", "Customer Churn", "Employee Records"]


def load_file(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV or Excel file into a DataFrame.

    Parameters
    ----------
    uploaded_file
        A Streamlit UploadedFile object, or None.

    Returns
    -------
    pd.DataFrame or None
        The loaded dataset, or None if no file was provided.

    Raises
    ------
    ValueError
        If the file extension is not supported.
    """
    if uploaded_file is None:
        return None

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    elif filename.endswith(".xlsx") or filename.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    else:
        raise ValueError("Unsupported file format.")


def load_sample_dataset(name: str, n_rows: int = 500, random_seed: int = 42) -> pd.DataFrame:
    """
    Generate a small, realistic sample dataset for demoing the platform
    without requiring a file upload.

    Parameters
    ----------
    name : str
        One of the values in SAMPLE_DATASETS.
    n_rows : int
        Number of rows to generate.
    random_seed : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        A synthetic dataset, including some missing values and
        duplicates so cleaning features have something to work with.

    Raises
    ------
    ValueError
        If the sample name is not recognized.
    """
    rng = np.random.default_rng(random_seed)

    if name == "Retail Sales":
        df = pd.DataFrame({
            "order_id": np.arange(1, n_rows + 1),
            "order_date": pd.date_range("2024-01-01", periods=n_rows, freq="6h"),
            "city": rng.choice(
                ["Mumbai", "Delhi", "Bengaluru", "Pune", "Chennai", "Hyderabad"], n_rows
            ),
            "category": rng.choice(
                ["Electronics", "Apparel", "Home & Kitchen", "Books", "Beauty"], n_rows
            ),
            "quantity": rng.integers(1, 10, n_rows),
            "unit_price": rng.uniform(100, 5000, n_rows).round(2),
            "discount_pct": rng.uniform(0, 0.3, n_rows).round(2),
            "customer_rating": rng.choice([1, 2, 3, 4, 5, np.nan], n_rows, p=[0.03, 0.05, 0.12, 0.3, 0.45, 0.05]),
        })
        df["sales"] = (df["quantity"] * df["unit_price"] * (1 - df["discount_pct"])).round(2)

    elif name == "Customer Churn":
        df = pd.DataFrame({
            "customer_id": np.arange(1, n_rows + 1),
            "age": rng.integers(18, 70, n_rows),
            "gender": rng.choice(["Male", "Female"], n_rows),
            "tenure_months": rng.integers(1, 72, n_rows),
            "monthly_charges": rng.uniform(20, 150, n_rows).round(2),
            "contract_type": rng.choice(["Month-to-month", "One year", "Two year"], n_rows),
            "support_calls": rng.integers(0, 10, n_rows),
            "churned": rng.choice(["Yes", "No"], n_rows, p=[0.27, 0.73]),
        })

    elif name == "Employee Records":
        df = pd.DataFrame({
            "employee_id": np.arange(1, n_rows + 1),
            "department": rng.choice(
                ["Engineering", "Sales", "Marketing", "HR", "Finance"], n_rows
            ),
            "join_date": pd.date_range("2018-01-01", periods=n_rows, freq="3D"),
            "salary": rng.normal(65000, 18000, n_rows).round(2),
            "performance_score": rng.uniform(1, 5, n_rows).round(2),
            "years_experience": rng.integers(0, 25, n_rows),
            "remote": rng.choice(["Yes", "No"], n_rows),
        })

    else:
        raise ValueError(f"Unknown sample dataset: '{name}'.")

    # Introduce a handful of missing values and duplicate rows so cleaning
    # features have something meaningful to demonstrate.
    for col in rng.choice(df.columns, size=min(2, len(df.columns)), replace=False):
        missing_idx = rng.choice(df.index, size=max(1, n_rows // 40), replace=False)
        df.loc[missing_idx, col] = np.nan

    df = pd.concat([df, df.sample(n=max(1, n_rows // 50), random_state=random_seed)], ignore_index=True)

    return df
