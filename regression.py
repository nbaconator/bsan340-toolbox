"""Model preparation and statsmodels regression helpers."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import rankdata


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


def high_cardinality_id_columns(df: pd.DataFrame, target: str = None) -> list:
    """Return likely row identifiers, using names and near-unique values as clues."""
    n_rows = len(df)
    if n_rows == 0:
        return []
    flagged = []
    for column in df.columns:
        if column == target:
            continue
        name = str(column).lower().replace("-", "_").replace(" ", "_")
        unique_count = df[column].nunique(dropna=True)
        name_suggests_id = (name == "id" or name.endswith("_id") or name.startswith("id_"))
        near_unique = n_rows >= 20 and unique_count >= max(20, int(np.ceil(n_rows * 0.5)))
        if name_suggests_id or near_unique:
            flagged.append(column)
    return flagged


def constant_predictor_columns(df: pd.DataFrame, predictors: list) -> list:
    """Predictors with no observed variation (including entirely missing columns)."""
    return [column for column in predictors
            if column not in df.columns or df[column].nunique(dropna=True) <= 1]


def has_perfect_multicollinearity(df: pd.DataFrame, predictors: list) -> bool:
    """Check whether selected encoded predictors make a rank-deficient design."""
    predictors = [column for column in predictors if column in df.columns]
    if not predictors:
        return False
    work = df[predictors].replace([np.inf, -np.inf], np.nan).dropna()
    if work.empty:
        return False
    estimated_terms = sum(max(1, int(work[column].nunique(dropna=True)) - 1)
                          if not pd.api.types.is_numeric_dtype(work[column]) else 1
                          for column in predictors)
    if estimated_terms > 250:
        return False
    encoded = pd.get_dummies(work, drop_first=True, dtype=float).apply(pd.to_numeric, errors="coerce")
    if "const" in encoded.columns:
        encoded = encoded.rename(columns={"const": "const_predictor"})
    encoded = encoded.loc[:, encoded.nunique(dropna=True) > 1]
    if encoded.shape[1] > 1000:
        return False
    design = sm.add_constant(encoded, has_constant="add")
    sample = design.iloc[:10000].to_numpy(dtype=float)
    return np.linalg.matrix_rank(sample) < design.shape[1]


def fit_model(df: pd.DataFrame, target: str, predictors: list, model_type: str):
    predictors = list(dict.fromkeys(predictors))
    if target in predictors:
        raise ValueError("Choose different columns for the outcome and predictors.")
    if target not in df.columns:
        raise ValueError("Choose an outcome column that exists in the active dataset.")
    missing_predictors = [column for column in predictors if column not in df.columns]
    if missing_predictors:
        raise ValueError("One or more selected predictors are no longer available. Reselect the columns.")
    if not predictors:
        raise ValueError("Select at least one predictor with usable variation.")
    removed_constants = constant_predictor_columns(df, predictors)
    predictors = [column for column in predictors if column not in removed_constants]
    if not predictors:
        raise ValueError("All selected predictors are constant or empty. Choose columns with more than one observed value.")
    estimated_terms = sum(max(1, int(df[column].nunique(dropna=True)) - 1)
                          if not pd.api.types.is_numeric_dtype(df[column]) else 1
                          for column in predictors)
    if estimated_terms > 250:
        raise ValueError("This selection creates too many encoded predictors. Remove high-cardinality columns or select fewer categories (maximum 250 encoded terms).")
    work = df[[target] + predictors].replace([np.inf, -np.inf], np.nan).dropna().copy()
    y_raw = work.pop(target)
    if model_type == "Logistic Regression":
        if y_raw.nunique() != 2:
            raise ValueError("Logistic regression requires exactly two unique outcome values after removing incomplete rows.")
        values = list(pd.unique(y_raw))
        y = y_raw.map({values[0]: 0, values[1]: 1}).astype(int)
        target_labels = {0: str(values[0]), 1: str(values[1])}
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        if y.isna().any():
            raise ValueError("OLS requires a numeric target. Choose a numeric variable or use logistic regression.")
        target_labels = None
    X = pd.get_dummies(work, drop_first=True, dtype=float)
    X = X.apply(pd.to_numeric, errors="coerce")
    if "const" in X.columns:
        X = X.rename(columns={"const": "const_predictor"})
    if X.shape[1] > 250:
        raise ValueError("This selection creates too many encoded predictors. Remove high-cardinality columns or select fewer categories (maximum 250 encoded terms).")
    valid = y.notna() & X.notna().all(axis=1)
    y, X = y.loc[valid], X.loc[valid]
    if len(y) < 2:
        raise ValueError("There are too few complete rows to fit this model. Keep more rows or reduce missing values.")
    if model_type == "Logistic Regression" and y.nunique() != 2:
        raise ValueError("Logistic regression requires exactly two unique outcome values in the complete model rows.")
    X = sm.add_constant(X, has_constant="add")
    if X.shape[1] < 2:
        raise ValueError("The selected predictors do not contain usable variation. Choose a different predictor.")
    if len(X) <= X.shape[1]:
        raise ValueError("There are too few complete rows for the number of selected model terms. Remove predictors or keep more rows.")
    if np.linalg.matrix_rank(X.iloc[:10000].to_numpy(dtype=float)) < X.shape[1]:
        raise ValueError("The selected predictors are perfectly collinear. Remove a duplicate or redundant predictor and try again.")
    try:
        model = sm.Logit(y, X).fit(disp=False) if model_type == "Logistic Regression" else sm.OLS(y, X).fit()
    except np.linalg.LinAlgError as exc:
        raise ValueError("The model matrix is singular. Remove redundant predictors or choose fewer categories.") from exc
    except Exception as exc:
        name = type(exc).__name__.lower()
        if "separation" in name or "convergence" in name:
            raise ValueError("The logistic model could not separate the outcome reliably. Try fewer predictors or a different outcome.") from exc
        raise
    if not np.isfinite(np.asarray(model.params, dtype=float)).all():
        raise ValueError("The model produced unstable coefficients. Remove redundant predictors or simplify the selection.")
    return model, X, y, target_labels


def significant_table(model: object, model_type: str) -> pd.DataFrame:
    params = model.params
    table = pd.DataFrame({"Coefficient": params, "Std. Error": model.bse,
                          "p-value": model.pvalues})
    table = table.loc[table["p-value"] < 0.05].copy()
    if model_type == "Logistic Regression":
        table["Odds Ratio"] = np.exp(table["Coefficient"].clip(-700, 700))
    return table.sort_values("p-value")


def residual_figure(model: object, X: pd.DataFrame, y: pd.Series):
    fitted = model.predict(X)
    residuals = y - fitted
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=DARK_BG)
    ax.scatter(fitted, residuals, alpha=0.78, color=CYAN, edgecolors="none")
    ax.axhline(0, color=AMBER, linestyle="--", linewidth=1.5)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs. fitted values")
    _style_axes(fig, ax)
    fig.tight_layout()
    return fig


def forward_selection(df: pd.DataFrame, target: str, predictors: list,
                      criterion: str = "AIC") -> tuple:
    """Greedily add encoded terms while the chosen information criterion improves."""
    work = df[[target] + predictors].dropna().copy()
    y = pd.to_numeric(work.pop(target), errors="coerce")
    valid = y.notna()
    raw_x = work.loc[valid]
    y = y.loc[valid]
    all_x = pd.get_dummies(raw_x, drop_first=True, dtype=float).apply(pd.to_numeric, errors="coerce")
    if "const" in all_x.columns:
        all_x = all_x.rename(columns={"const": "const_predictor"})
    valid = all_x.notna().all(axis=1)
    all_x, y = all_x.loc[valid], y.loc[valid]
    if all_x.empty or len(y) < 3:
        raise ValueError("Not enough complete observations and predictor terms for selection.")

    full_x = sm.add_constant(all_x, has_constant="add")
    full_model = sm.OLS(y, full_x).fit()
    selected = []
    intercept_x = pd.DataFrame({"const": np.ones(len(y))}, index=y.index)
    current_model = sm.OLS(y, intercept_x).fit()
    score_name = criterion.lower()
    while len(selected) < all_x.shape[1]:
        remaining = [column for column in all_x.columns if column not in selected]
        candidates = []
        for column in remaining:
            cols = selected + [column]
            candidate = sm.OLS(y, sm.add_constant(all_x[cols], has_constant="add")).fit()
            candidates.append((getattr(candidate, score_name), column, candidate))
        score, column, candidate = min(candidates, key=lambda item: item[0])
        if score < getattr(current_model, score_name) - 1e-8:
            selected.append(column)
            current_model = candidate
        else:
            break
    return full_model, current_model, selected


def regression_results_table(model: object, model_type: str) -> pd.DataFrame:
    table = pd.DataFrame({"Coefficient": model.params, "Std. Error": model.bse,
                          "Statistic": model.tvalues if model_type == "OLS Linear Regression" else model.tvalues,
                          "p-value": model.pvalues})
    ci = model.conf_int()
    table["CI Lower"] = ci.iloc[:, 0]
    table["CI Upper"] = ci.iloc[:, 1]
    if model_type == "Logistic Regression":
        table["Odds Ratio"] = np.exp(table["Coefficient"].clip(-700, 700))
    return table


def classification_metrics(y_true: pd.Series, probabilities: np.ndarray,
                           threshold: float) -> tuple:
    actual = np.asarray(y_true, dtype=int)
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    matrix = np.zeros((2, 2), dtype=int)
    for actual_value, predicted_value in zip(actual, predicted):
        matrix[actual_value, predicted_value] += 1
    tn, fp, fn, tp = matrix.ravel()
    accuracy = (tp + tn) / max(len(actual), 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    pos_count = int(actual.sum())
    neg_count = len(actual) - pos_count
    if pos_count and neg_count:
        ranks = rankdata(probabilities)
        auc = (ranks[actual == 1].sum() - pos_count * (pos_count + 1) / 2) / (pos_count * neg_count)
        order = np.argsort(-np.asarray(probabilities), kind="mergesort")
        sorted_actual = actual[order]
        sorted_prob = np.asarray(probabilities)[order]
        tp_curve = np.cumsum(sorted_actual == 1)
        fp_curve = np.cumsum(sorted_actual == 0)
        last_indices = np.r_[np.where(np.diff(sorted_prob) != 0)[0], len(sorted_prob) - 1]
        tpr = np.r_[0, tp_curve[last_indices] / pos_count]
        fpr = np.r_[0, fp_curve[last_indices] / neg_count]
    else:
        auc, fpr, tpr = float("nan"), np.array([0, 1]), np.array([0, 1])
    return matrix, {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "AUC": auc}, fpr, tpr


def roc_figure(fpr: np.ndarray, tpr: np.ndarray, auc: float):
    fig, ax = plt.subplots(figsize=(6.5, 4.5), facecolor=DARK_BG)
    ax.plot(fpr, tpr, color=CYAN, linewidth=2.2, label=f"ROC (AUC = {auc:.3f})" if np.isfinite(auc) else "ROC (AUC unavailable)")
    ax.plot([0, 1], [0, 1], linestyle="--", color=CORAL, alpha=0.85, label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Receiver operating characteristic")
    _style_axes(fig, ax)
    legend = ax.legend(loc="lower right", facecolor=DARK_BG, edgecolor=GRID, framealpha=0.95)
    for label in legend.get_texts():
        label.set_color(LIGHT_TEXT)
    fig.tight_layout()
    return fig
