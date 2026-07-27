"""
ai.py

A rule-based natural-language-to-chart abstraction layer for the AI
Assistant page. No paid API is used; prompts are parsed with simple
keyword and column-name matching. `generate_code` returns Plotly Express
code the user can copy, and the abstraction is designed so a real LLM
(Gemini, OpenAI, etc.) can later be swapped in behind the same three
function signatures.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd

_CHART_KEYWORDS: Dict[str, List[str]] = {
    "Scatter": ["scatter", "relationship between", "vs", "versus"],
    "Line": ["trend", "over time", "line chart", "time series"],
    "Bar": ["compare", "comparison", "by", "bar chart", "rank"],
    "Histogram": ["distribution of", "histogram", "spread of"],
    "Box": ["box plot", "boxplot", "outliers in"],
    "Pie": ["share of", "pie chart", "proportion", "percentage of"],
    "Heatmap": ["correlation", "heatmap"],
    "Area": ["area chart", "cumulative"],
    "Violin": ["violin"],
    "Bubble": ["bubble chart"],
    "Treemap": ["treemap", "hierarchy"],
    "Sunburst": ["sunburst"],
    "Density": ["density"],
}

_AGGREGATION_KEYWORDS: Dict[str, List[str]] = {
    "sum": ["total", "sum of"],
    "mean": ["average", "mean"],
    "median": ["median"],
    "count": ["count", "number of"],
    "max": ["highest", "maximum", "max"],
    "min": ["lowest", "minimum", "min"],
}


def _find_matching_columns(prompt_lower: str, columns: List[str]) -> List[str]:
    """Find dataset column names that appear (as whole words) in the prompt."""
    matches = []

    for col in columns:
        col_pattern = re.escape(col.lower()).replace(r"\ ", r"[\s_]*")

        if re.search(rf"\b{col_pattern}\b", prompt_lower):
            matches.append(col)

    return matches


def parse_prompt(prompt: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Parse a natural-language chart request into a structured specification.

    Parameters
    ----------
    prompt : str
        The user's free-text request, e.g. "Show sales by city".
    df : pd.DataFrame
        The active dataset, used to match column names mentioned in the prompt.

    Returns
    -------
    dict
        A structured request with keys: "chart_type", "x", "y", "color",
        "aggregation", and "matched_columns". Any field that couldn't be
        confidently inferred is set to None.
    """
    prompt_lower = prompt.lower().strip()
    columns = df.columns.tolist() if df is not None else []

    matched_columns = _find_matching_columns(prompt_lower, columns)

    chart_type = None
    for candidate_type, keywords in _CHART_KEYWORDS.items():
        if any(keyword in prompt_lower for keyword in keywords):
            chart_type = candidate_type
            break

    aggregation = "none"
    for agg_name, keywords in _AGGREGATION_KEYWORDS.items():
        if any(keyword in prompt_lower for keyword in keywords):
            aggregation = agg_name
            break

    numeric_cols = df.select_dtypes(include="number").columns.tolist() if df is not None else []
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist() if df is not None else []

    matched_numeric = [c for c in matched_columns if c in numeric_cols]
    matched_categorical = [c for c in matched_columns if c in categorical_cols]

    x_col = matched_categorical[0] if matched_categorical else (matched_columns[0] if matched_columns else None)
    y_col = matched_numeric[0] if matched_numeric else None

    if y_col == x_col:
        y_col = None

    color_col = None
    if len(matched_categorical) > 1:
        color_col = matched_categorical[1]

    return {
        "prompt": prompt,
        "chart_type": chart_type,
        "x": x_col,
        "y": y_col,
        "color": color_col,
        "aggregation": aggregation,
        "matched_columns": matched_columns,
    }


def recommend_chart(df: pd.DataFrame, parsed: Dict[str, Any]) -> str:
    """
    Recommend a chart type when the prompt parser could not confidently
    detect one, based on the dtypes of the matched columns.

    Parameters
    ----------
    df : pd.DataFrame
        The active dataset.
    parsed : dict
        Output of `parse_prompt`.

    Returns
    -------
    str
        A recommended chart type from the supported chart list.
    """
    if parsed.get("chart_type"):
        return parsed["chart_type"]

    x, y = parsed.get("x"), parsed.get("y")

    if x is None:
        return "Bar"

    x_is_numeric = x in df.select_dtypes(include="number").columns if df is not None else False

    if x_is_numeric and y and y in df.select_dtypes(include="number").columns:
        return "Scatter"

    if not x_is_numeric and y:
        return "Bar"

    if x_is_numeric and not y:
        return "Histogram"

    return "Bar"


def generate_code(parsed: Dict[str, Any]) -> str:
    """
    Generate a copy-pasteable Plotly Express code snippet for the parsed
    chart request, using this project's `create_chart` helper.

    Parameters
    ----------
    parsed : dict
        Output of `parse_prompt`, optionally with a "chart_type" filled
        in by `recommend_chart` if it was originally None.

    Returns
    -------
    str
        A Python code string the user can copy into their own script.
    """
    chart_type = parsed.get("chart_type") or "Bar"
    x = parsed.get("x") or "<x_column>"
    y = parsed.get("y")
    color = parsed.get("color")
    aggregation = parsed.get("aggregation", "none")

    lines = [
        "from utils.visualization import create_chart",
        "",
        "fig = create_chart(",
        "    df,",
        f'    chart_type="{chart_type}",',
        f'    x="{x}",',
    ]

    if y:
        lines.append(f'    y="{y}",')
    if color:
        lines.append(f'    color="{color}",')
    if aggregation != "none":
        lines.append(f'    aggregation="{aggregation}",')

    lines.append(")")
    lines.append("fig.show()")

    return "\n".join(lines)
