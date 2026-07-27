"""
exporter.py

Export utilities: CSV/Excel dataset export, Plotly chart image export
(PNG/SVG), and a consolidated PDF report combining summary stats,
insights, and the cleaning log.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


# ==============================================================
# DATASET EXPORT
# ==============================================================

def dataframe_to_csv(df: pd.DataFrame) -> bytes:
    """
    Convert a DataFrame to CSV bytes for st.download_button.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to export.

    Returns
    -------
    bytes
        UTF-8 encoded CSV content.
    """
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel(df: pd.DataFrame) -> io.BytesIO:
    """
    Convert a DataFrame to an in-memory Excel workbook.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to export.

    Returns
    -------
    io.BytesIO
        A seeked-to-zero buffer containing the .xlsx file bytes.
    """
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")

    output.seek(0)
    return output


# ==============================================================
# CHART IMAGE EXPORT
# ==============================================================

def chart_to_png(fig: go.Figure, width: int = 1000, height: int = 600, scale: int = 2) -> bytes:
    """
    Render a Plotly figure to PNG bytes.

    Parameters
    ----------
    fig : go.Figure
        The chart to export.
    width, height : int
        Output image dimensions in pixels.
    scale : int
        Resolution multiplier.

    Returns
    -------
    bytes
        PNG image bytes.

    Raises
    ------
    RuntimeError
        If the "kaleido" package is not installed, since it is required
        for static image export from Plotly.
    """
    try:
        return fig.to_image(format="png", width=width, height=height, scale=scale)
    except (ValueError, ImportError) as exc:
        raise RuntimeError(
            "PNG export requires the 'kaleido' package. Install it with "
            "'pip install kaleido' and try again."
        ) from exc


def chart_to_svg(fig: go.Figure, width: int = 1000, height: int = 600) -> bytes:
    """
    Render a Plotly figure to SVG bytes.

    Parameters
    ----------
    fig : go.Figure
        The chart to export.
    width, height : int
        Output image dimensions in pixels.

    Returns
    -------
    bytes
        SVG image bytes.

    Raises
    ------
    RuntimeError
        If the "kaleido" package is not installed.
    """
    try:
        return fig.to_image(format="svg", width=width, height=height)
    except (ValueError, ImportError) as exc:
        raise RuntimeError(
            "SVG export requires the 'kaleido' package. Install it with "
            "'pip install kaleido' and try again."
        ) from exc


# ==============================================================
# PDF REPORT (Feature 8)
# ==============================================================

def generate_pdf_report(
    df: pd.DataFrame,
    quality_score: Optional[Dict[str, Any]] = None,
    insights: Optional[List[Dict[str, Any]]] = None,
    cleaning_log: Optional[List[Dict[str, str]]] = None,
    chart_images: Optional[List[bytes]] = None,
    report_title: str = "Data Analysis Report",
) -> bytes:
    """
    Build a multi-section PDF report summarizing a dataset.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to summarize.
    quality_score : dict, optional
        Output of `helpers.calculate_data_quality_score` (score + breakdown).
    insights : list of dict, optional
        Output of `insights.generate_insights`.
    cleaning_log : list of dict, optional
        Output of `cleaner.CleaningHistory.log`.
    chart_images : list of bytes, optional
        Pre-rendered PNG bytes of charts to embed (e.g. from `chart_to_png`).
    report_title : str
        Title shown at the top of the report.

    Returns
    -------
    bytes
        The generated PDF file content.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=20, spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], spaceBefore=16, spaceAfter=8,
    )
    body_style = styles["BodyText"]

    story: List[Any] = [Paragraph(report_title, title_style)]

    # ---- Summary section ----
    story.append(Paragraph("Summary", heading_style))

    summary_data = [
        ["Rows", f"{df.shape[0]:,}"],
        ["Columns", f"{df.shape[1]:,}"],
        ["Missing Values", f"{int(df.isnull().sum().sum()):,}"],
        ["Duplicate Rows", f"{int(df.duplicated().sum()):,}"],
        ["Memory Usage (MB)", f"{round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2)}"],
    ]

    if quality_score:
        summary_data.append(["Data Quality Score", f"{quality_score.get('score', 'N/A')} / 100"])

    story.append(_build_table(summary_data, col_widths=[7 * cm, 7 * cm]))

    # ---- Statistics section ----
    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:
        story.append(Paragraph("Descriptive Statistics", heading_style))
        desc = numeric_df.describe().round(2).reset_index()
        stats_table_data = [desc.columns.tolist()] + desc.values.tolist()
        story.append(_build_table(stats_table_data))

    # ---- Insights section ----
    if insights:
        story.append(Paragraph("Automated Insights", heading_style))

        for insight in insights:
            text = f"<b>{insight['title']}:</b> {insight['value']} &ndash; {insight['description']}"
            story.append(Paragraph(text, body_style))
            story.append(Spacer(1, 4))

    # ---- Charts section ----
    if chart_images:
        story.append(Paragraph("Charts", heading_style))

        for img_bytes in chart_images:
            from reportlab.platypus import Image
            img_buffer = io.BytesIO(img_bytes)
            story.append(Image(img_buffer, width=16 * cm, height=9.6 * cm))
            story.append(Spacer(1, 10))

    # ---- Cleaning log section ----
    if cleaning_log:
        story.append(Paragraph("Cleaning Operation Log", heading_style))
        log_data = [["Operation", "Timestamp"]] + [
            [entry.get("operation", ""), entry.get("timestamp", "")] for entry in cleaning_log
        ]
        story.append(_build_table(log_data))

    doc.build(story)
    buffer.seek(0)

    return buffer.getvalue()


def _build_table(data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
    """
    Build a consistently styled reportlab Table from a list of rows.

    Parameters
    ----------
    data : list of list
        Table rows, first row treated as the header.
    col_widths : list of float, optional
        Explicit column widths in points.

    Returns
    -------
    Table
        A styled reportlab flowable ready to append to a document story.
    """
    str_data = [[str(cell) for cell in row] for row in data]
    table = Table(str_data, colWidths=col_widths, repeatRows=1)

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f4f6")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))

    return table
