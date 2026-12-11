"""OpenAI-backed dataset Q&A with a graceful no-key state."""

import os
import pandas as pd
import streamlit as st


def dataset_context(df: pd.DataFrame, regression_metrics: dict = None) -> str:
    numeric = df.select_dtypes(include="number")
    stats = numeric.describe().round(3).to_string() if not numeric.empty else "No numeric columns."
    context = (f"Rows: {len(df)}; columns: {len(df.columns)}\n"
               f"Columns and types: {df.dtypes.astype(str).to_dict()}\n"
               f"Numeric summary:\n{stats}")
    if regression_metrics:
        context += f"\nRecent regression results: {regression_metrics}"
    return context


def get_secrets_api_key() -> str:
    """Read the OpenAI key from Streamlit Secrets without exposing it."""
    try:
        return str(st.secrets["OPENAI_API_KEY"] or "").strip()
    except Exception:
        # Accessing st.secrets without a local secrets file can raise in Streamlit.
        return ""


def get_api_key_source(user_key: str = ""):
    """Report the active key source, following Secrets > environment > sidebar."""
    if get_secrets_api_key():
        return "secrets"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "environment"
    if (user_key or "").strip():
        return "sidebar"
    return None


def resolve_api_key(user_key: str = "") -> str:
    """Resolve the API key in priority order: Streamlit Secrets, env, sidebar."""
    return (get_secrets_api_key()
            or os.getenv("OPENAI_API_KEY", "").strip()
            or (user_key or "").strip())


def ask_assistant(messages: list, context: str, api_key: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": (
            "You are a concise business analytics assistant. Answer using the dataset context "
            "when relevant, explain statistical results in plain language, and distinguish "
            "association from causation. Dataset context:\n" + context
        )}] + messages,
        temperature=0.3,
    )
    return response.choices[0].message.content or "I couldn't produce a response."
