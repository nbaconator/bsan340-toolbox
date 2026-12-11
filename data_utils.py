"""Upload sanitizing, cached file loading, and formatted-number parsing."""

from io import BytesIO
import re

import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner="Loading and cleaning your data...")
def load_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Cache CSV/Excel reads (including large uploads) and sanitize the result."""
    if filename.lower().endswith(".csv"):
        try:
            frame = pd.read_csv(BytesIO(file_bytes), encoding="utf-8-sig")
        except UnicodeDecodeError:
            frame = pd.read_csv(BytesIO(file_bytes), encoding="cp1252")
    elif filename.lower().endswith(".xlsx"):
        frame = pd.read_excel(BytesIO(file_bytes), engine="openpyxl")
    else:
        raise ValueError("Use a CSV or .xlsx file.")
    return sanitize_dataframe(frame)


def sanitize_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize headers and remove completely empty rows/columns."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("The uploaded file did not contain a data table.")
    cleaned = frame.copy()
    headers = [str(column).strip() or f"Unnamed column {index + 1}"
               for index, column in enumerate(cleaned.columns)]
    unique_headers = []
    counts = {}
    for header in headers:
        counts[header] = counts.get(header, 0) + 1
        unique_headers.append(header if counts[header] == 1 else f"{header}__{counts[header]}")
    cleaned.columns = unique_headers
    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda value: np.nan if isinstance(value, str) and not value.strip() else value
        )
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(axis=0, how="all").dropna(axis=1, how="all")
    return cleaned.reset_index(drop=True)


def formatted_numeric_columns(frame: pd.DataFrame) -> list:
    """Find text columns containing consistently formatted money/percent values."""
    candidates = []
    marker = re.compile(r"(?:[$€£¥%]|\b(?:USD|CAD|EUR|GBP)\b)", re.IGNORECASE)
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            continue
        values = series.dropna().astype(str).str.strip()
        if values.empty or not values.map(lambda value: bool(marker.search(value))).any():
            continue
        parsed = values.map(parse_formatted_number)
        if parsed.notna().mean() >= 0.7:
            candidates.append(column)
    return candidates


def parse_formatted_number(value):
    """Parse currency and percentage text; percentages become proportions."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    is_percent = "%" in text
    is_negative = text.startswith("(") and text.endswith(")")
    text = text.strip("() ")
    text = re.sub(r"(?i)\b(?:USD|CAD|EUR|GBP)\b", "", text)
    text = re.sub(r"[$€£¥,%\s]", "", text)
    try:
        number = float(text)
    except (TypeError, ValueError):
        return np.nan
    if is_negative:
        number = -abs(number)
    return number / 100 if is_percent else number


def parse_formatted_columns(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Convert selected formatted text columns to numeric values."""
    cleaned = frame.copy()
    for column in columns:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].map(parse_formatted_number)
    return cleaned
