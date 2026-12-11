"""Reusable exploratory data analysis helpers and charts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr


DARK_BG = "#162032"
CYAN = "#38BDF8"
CORAL = "#FB7185"
AMBER = "#FBBF24"
LIGHT_TEXT = "#CBD5E1"
GRID = "#26354D"


def _style_axes(fig, ax):
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=LIGHT_TEXT, labelcolor=LIGHT_TEXT)
    ax.xaxis.label.set_color(LIGHT_TEXT)
    ax.yaxis.label.set_color(LIGHT_TEXT)
    ax.title.set_color("#F1F5F9")
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(color=GRID, alpha=0.75, linewidth=0.7)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return pd.DataFrame(columns=["count", "mean", "std", "min", "25%", "median", "75%", "max"])
    out = numeric.describe().T.rename(columns={"50%": "median"})
    return out[["count", "mean", "std", "min", "25%", "median", "75%", "max"]]


def categorical_frequencies(df: pd.DataFrame, column: str) -> pd.DataFrame:
    counts = df[column].value_counts(dropna=False).rename_axis("Value").reset_index(name="Count")
    counts["Percent"] = (counts["Count"] / max(len(df), 1) * 100).round(1)
    return counts


def distribution_figure(series: pd.Series, kind: str):
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=DARK_BG)
    if kind == "Histogram":
        sns.histplot(series.dropna(), kde=True, ax=ax, color=CYAN,
                     edgecolor=DARK_BG, line_kws={"color": AMBER, "linewidth": 2})
        ax.set_ylabel("Count")
        ax.set_xlabel(series.name)
        ax.grid(axis="y")
    else:
        sns.boxplot(x=series, ax=ax, color="#24344B",
                    boxprops={"edgecolor": CYAN},
                    medianprops={"color": AMBER, "linewidth": 2},
                    whiskerprops={"color": LIGHT_TEXT}, capprops={"color": LIGHT_TEXT},
                    flierprops={"markerfacecolor": CORAL, "markeredgecolor": CORAL})
        ax.set_xlabel(series.name)
    ax.set_title(f"{kind} of {series.name}")
    _style_axes(fig, ax)
    fig.tight_layout()
    return fig


def grouped_boxplot_figure(df: pd.DataFrame, x: str, y: str):
    """Show a numeric measure's distribution within each categorical group."""
    plot_data = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    if plot_data.empty:
        raise ValueError("No complete rows are available for this boxplot.")
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=DARK_BG)
    sns.boxplot(data=plot_data, x=x, y=y, ax=ax, color="#24344B",
                boxprops={"edgecolor": CYAN},
                medianprops={"color": AMBER, "linewidth": 2},
                whiskerprops={"color": LIGHT_TEXT}, capprops={"color": LIGHT_TEXT},
                flierprops={"markerfacecolor": CORAL, "markeredgecolor": CORAL})
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} by {x}")
    _style_axes(fig, ax)
    fig.tight_layout()
    return fig


def scatter_figure(df: pd.DataFrame, x: str, y: str):
    plot_data = df[[x, y]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if plot_data.empty:
        raise ValueError("No complete numeric pairs are available for this scatterplot.")
    if len(plot_data) >= 3 and plot_data[x].nunique() > 1 and plot_data[y].nunique() > 1:
        correlation, p_value = pearsonr(plot_data[x], plot_data[y])
        p_label = f"p = {p_value:.3g}"
        stat_label = f"Pearson r = {correlation:.3f}, {p_label}"
    else:
        stat_label = "Pearson r and p-value unavailable (need at least 3 varied pairs)"
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=DARK_BG)
    sns.regplot(data=plot_data, x=x, y=y, ax=ax, color=CYAN,
                scatter_kws={"alpha": 0.72, "s": 35, "edgecolors": "none"},
                line_kws={"color": CORAL, "linewidth": 2})
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} vs. {x}\n{stat_label}")
    _style_axes(fig, ax)
    fig.tight_layout()
    return fig


def correlation_figure(df: pd.DataFrame):
    corr = df.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(max(6, len(corr.columns) * 0.8), max(4, len(corr.columns) * 0.65)), facecolor=DARK_BG)
    sns.heatmap(corr, annot=len(corr.columns) <= 12, cmap="icefire", center=0,
                fmt=".2f", square=True, ax=ax, annot_kws={"color": "#F1F5F9"},
                cbar_kws={"shrink": 0.85})
    ax.set_title("Numeric variable correlations")
    _style_axes(fig, ax)
    ax.grid(False)
    if ax.collections and ax.collections[0].colorbar:
        colorbar = ax.collections[0].colorbar
        colorbar.ax.tick_params(colors=LIGHT_TEXT)
        colorbar.outline.set_edgecolor(GRID)
    fig.tight_layout()
    return corr, fig
