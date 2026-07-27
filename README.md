# Retail Intelligence Platform

A modern Streamlit business-intelligence workspace for uploading, cleaning,
analyzing, visualizing, and reporting on tabular datasets.

## Structure

```
app.py
pages/
    1_Upload.py
    2_Data_Cleaning.py
    3_Data_Analysis.py
    4_Visualization.py
    5_Dashboard.py
    6_AI_Assistant.py
utils/
    loader.py
    cleaner.py
    statistics.py
    visualization.py
    exporter.py
    helpers.py
    insights.py
    ai.py
    filters.py
    style.py
```

## Setup

```
pip install -r requirements.txt
streamlit run app.py
```

`kaleido` is required only for PNG/SVG chart export and embedding charts in the PDF report.

## Getting started without a file

The Upload page also lets you load a built-in sample dataset (Retail Sales,
Customer Churn, or Employee Records) so you can explore every feature
without needing a CSV/Excel file on hand.
