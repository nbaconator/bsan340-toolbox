"""Business Analytics Toolbox: data overview, EDA, regression, and AI Q&A."""

import hashlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.api as sm

from ai_assistant import ask_assistant, dataset_context, get_api_key_source, resolve_api_key
from data_utils import (formatted_numeric_columns, load_uploaded_file,
                        parse_formatted_columns, sanitize_dataframe)
from eda import (categorical_frequencies, correlation_figure, distribution_figure,
                 grouped_boxplot_figure, numeric_summary, scatter_figure)
from regression import (classification_metrics, constant_predictor_columns,
                        fit_model, forward_selection, has_perfect_multicollinearity,
                        high_cardinality_id_columns, regression_results_table,
                        residual_figure, roc_figure, significant_table)
from sample_data import load_sample_data


def build_predictor_input_metadata(training_frame, predictors):
    """Capture the raw input defaults and category levels used by a fitted model."""
    metadata = {}
    for column in predictors:
        series = training_frame[column]
        dtype = series.dtype
        numeric_input = pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
        if numeric_input:
            values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            median = float(values.median()) if not values.empty else 0.0
            if not np.isfinite(median):
                median = 0.0
            integer = pd.api.types.is_integer_dtype(dtype)
            metadata[column] = {
                "kind": "numeric",
                "default": int(round(median)) if integer else median,
                "integer": integer,
            }
            continue

        values = series.dropna()
        mode = series.mode(dropna=True)
        default = mode.iloc[0] if not mode.empty else (values.iloc[0] if not values.empty else None)
        categorical_dtype = isinstance(dtype, pd.CategoricalDtype)
        dummy_encoded = categorical_dtype or pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
        if categorical_dtype:
            options = list(dtype.categories)
        else:
            options = list(pd.unique(values))
            if dummy_encoded:
                try:
                    options = sorted(options)
                except TypeError:
                    pass
        metadata[column] = {
            "kind": "categorical",
            "default": default,
            "options": options,
            "dummy_encoded": dummy_encoded,
            "levels": options if dummy_encoded else None,
        }
    return metadata


def render_chart(label, builder, *args):
    """Render a Matplotlib chart without exposing a traceback to the user."""
    figure = None
    try:
        figure = builder(*args)
        st.pyplot(figure, use_container_width=True)
    except Exception:
        st.warning(f"{label} could not be rendered. Try selecting numeric columns with valid, non-empty values.")
    finally:
        if figure is not None:
            plt.close(figure)


def friendly_model_error(error):
    """Keep known validation details while hiding low-level library exceptions."""
    message = str(error)
    safe_prefixes = (
        "Choose different columns", "Choose an outcome column", "One or more selected predictors",
        "Select at least one predictor", "All selected predictors", "This selection creates too many",
        "The logistic target", "Logistic regression requires", "OLS requires", "There are too few",
        "The selected predictors", "The model matrix", "The logistic model", "The model produced",
    )
    if isinstance(error, ValueError) and message.startswith(safe_prefixes):
        return message
    name = type(error).__name__.lower()
    if "separation" in name or "convergence" in name:
        return "The logistic model could not converge. Try fewer predictors or choose an outcome with more balanced classes."
    if "singular" in message.lower() or isinstance(error, np.linalg.LinAlgError):
        return "The model matrix is singular. Remove redundant predictors and try again."
    return "Check that the outcome is valid, predictors contain usable variation, and enough complete rows remain."


def render_user_guide():
    """Show the workflow, statistical reference, and built-in sample schema."""
    st.subheader("User Guide & Methodology")
    st.caption("A short walkthrough and plain-English reference for the analysis tools in this app.")

    st.markdown("### Quick start")
    steps = [
        ("01", "Upload or load sample", "Add a CSV/XLSX from the sidebar, or load the built-in freight shipment dataset."),
        ("02", "Inspect and clean", "Review rows, columns, types, and missingness in Data Overview; choose a cleaning option in the sidebar."),
        ("03", "Explore patterns", "Use EDA to check distributions, compare numeric variables, and review correlations."),
        ("04", "Model and interpret", "Fit OLS or logistic regression, try a what-if scenario, then ask the AI Assistant about your results."),
    ]
    step_columns = st.columns(4, gap="medium")
    for column, (number, title, description) in zip(step_columns, steps):
        with column.container(border=True):
            st.markdown(f"#### <span style='color:#38BDF8'>{number}</span> · {title}", unsafe_allow_html=True)
            st.write(description)

    st.markdown("### Statistical reference")
    with st.expander("EDA metrics: mean, median, IQR, and Pearson correlation"):
        st.markdown("""
        - **Mean:** sum of observed values divided by the number of observations. It uses every value and can be pulled by extreme observations.
        - **Median:** the middle value after sorting. It is less affected by extreme observations and can better represent a skewed distribution.
        - **Interquartile range (IQR):** 75th percentile minus 25th percentile. It describes the spread of the middle half of the data.
        - **Pearson correlation (r):** standardized covariance between two numeric variables, ranging from −1 to +1. Values near either end indicate a stronger linear association; correlation alone does not establish causation.
        """)
    with st.expander("OLS linear regression: R-squared, significance, selection, and residuals"):
        st.markdown("""
        - **R-squared:** `1 − SSE/SST`, the share of outcome variation explained by the fitted model relative to its mean-only baseline.
        - **Adjusted R-squared:** adjusts R-squared for the number of fitted predictors and observations: `1 − (1 − R²)(n − 1)/(n − k − 1)`. It can fall when added terms do not improve the model enough.
        - **p-value < 0.05:** under the null hypothesis that a coefficient is zero, the chance of seeing a test statistic at least this extreme. It is not the probability that the null is true, and it does not measure practical importance.
        - **AIC/BIC forward selection:** terms are added when they improve the chosen information criterion. Both balance fit against model complexity (`AIC = 2k − 2 log L`; `BIC = k log(n) − 2 log L`). Lower values are preferred when comparing models fit to the same outcome and rows; BIC penalizes complexity more strongly as the sample grows.
        - **Residuals vs. fitted:** residuals are observed minus predicted outcomes. A roughly pattern-free cloud around zero is more consistent with a useful linear form; curves or changing spread can flag nonlinearity or unequal error variance.
        """)
    with st.expander("Logistic regression: log-odds, odds ratios, thresholds, and ROC-AUC"):
        st.markdown("""
        - **Log-odds:** logistic regression models `log(p/(1−p))`, where `p` is the probability of the target value encoded as 1. A coefficient is the change in log-odds for a one-unit predictor increase, holding other terms fixed.
        - **Odds ratio:** `exp(coefficient)`. An odds ratio above 1 means higher odds of the value encoded as 1; below 1 means lower odds. For example, 1.20 corresponds to 20% higher odds, not a 20 percentage-point increase in probability.
        - **Pseudo R-squared:** this app reports McFadden’s value, `1 − (model log-likelihood / intercept-only log-likelihood)`. It summarizes improvement over the intercept-only model and is not the share of variance explained or directly comparable to OLS R-squared.
        - **Classification threshold:** predicted probabilities at or above the slider value are classified as 1. Raising the cutoff often reduces positive predictions and trades recall for precision; the best cutoff depends on the decision costs.
        - **Confusion matrix:** compares actual and predicted classes. The diagonal cells are correct predictions; off-diagonal cells are false positives and false negatives.
        - **ROC-AUC:** area under the receiver operating characteristic curve, which plots true-positive rate against false-positive rate across thresholds. 0.5 is chance-level ranking and 1.0 is perfect ranking; it does not measure probability calibration.
        """)
    st.caption("Regression fit metrics and classification diagnostics in this app are calculated on the complete rows used to fit the model. They are in-sample measures, not a holdout-set estimate of future performance.")

    st.markdown("### Built-in sample data dictionary")
    dictionary = pd.DataFrame([
        {"Column": "Shipment_ID", "Definition": "Unique shipment identifier from SHP-1001 through SHP-1500; exclude from regression predictors."},
        {"Column": "Warehouse_Hub", "Definition": "Origin warehouse hub: Chicago, Dallas, Atlanta, or Newark."},
        {"Column": "Carrier", "Definition": "Carrier handling the shipment: UPS, FedEx, DHL, or Regional_Freight."},
        {"Column": "Distance_Miles", "Definition": "Shipment route distance in miles (50–1,800)."},
        {"Column": "Package_Weight_Lbs", "Definition": "Package weight in pounds, ranging from 2 to 120 lbs."},
        {"Column": "Weather_Severity_Score", "Definition": "Synthetic route weather severity from 1.0 (mild) to 10.0 (severe)."},
        {"Column": "Expedited_Service", "Definition": "Binary service indicator: Yes or No."},
        {"Column": "Shipping_Cost_USD", "Definition": "Synthetic shipping cost in US dollars; continuous OLS outcome driven by distance, weight, service, carrier, hub, and noise."},
        {"Column": "Delayed_Delivery", "Definition": "Binary logistic outcome: 1 = Late, 0 = On-Time; generated from weather, distance, carrier, hub, service, and noise."},
    ])
    st.dataframe(dictionary, use_container_width=True, hide_index=True)

    st.markdown("### Example business questions")
    questions = [
        ("1 · Baseline cost and delay rates", "Which carriers and warehouse hubs show the highest baseline shipping costs and delivery delay rates, and how strongly do shipment distance and weight drive freight spend?"),
        ("2 · Expedited service and carrier costs", "Holding distance, package weight, and warehouse hub constant, how much does switching to Expedited Service or changing carriers add to the cost of a shipment?"),
        ("3 · Late-shipment drivers", "What operational and weather factors significantly increase the odds of a late shipment, and where should logistics leadership cut costs without hurting on-time delivery?"),
    ]
    question_columns = st.columns(3, gap="medium")
    for column, (title, question) in zip(question_columns, questions):
        with column.container(border=True):
            st.markdown(f"#### {title}")
            st.write(question)


st.set_page_config(layout="wide", page_title="BSAN 340 Analytics Toolbox", page_icon="📊")
st.markdown("""
<style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 1.7rem; padding-bottom: 2rem;}
    h1, h2, h3 {letter-spacing: -0.025em;}
    [data-testid="stMetric"] {padding: 0.9rem 1rem; background: #162032; border: 1px solid #26354D; border-radius: 0.75rem;}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] div {color: #CBD5E1;}
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {color: #38BDF8 !important; font-weight: 700;}
    [data-testid="stVerticalBlockBorderWrapper"] {background: #162032; border-color: #26354D; border-radius: 0.75rem;}
    [data-testid="stDataFrame"] {border: 1px solid #26354D; border-radius: 0.65rem; overflow: hidden;}
    [data-testid="stSidebar"] {border-right: 1px solid #26354D;}
    [data-baseweb="tab"][aria-selected="true"] {color: #38BDF8;}
    .stCaption {color: #94A3B8;}
</style>
""", unsafe_allow_html=True)
st.title("📊 BSAN 340 Analytics Toolbox")
st.caption("Explore business data, evaluate regression models, and turn analysis into clear decisions.")
st.caption("New here? Start with the 📘 User Guide & Methodology tab for a walkthrough and metric reference.")
st.divider()

if "source_data" not in st.session_state:
    st.session_state.source_data = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "regression_context" not in st.session_state:
    st.session_state.regression_context = None

with st.sidebar:
    st.header("Workspace")
    st.subheader("Data Source")
    uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
    if uploaded is not None:
        try:
            upload_token = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.session_state.get("uploaded_token") != upload_token:
                frame = load_uploaded_file(uploaded.getvalue(), uploaded.name)
                st.session_state.source_data = frame
                st.session_state.uploaded_name = uploaded.name
                st.session_state.uploaded_token = upload_token
                st.session_state.data_label = uploaded.name
                st.session_state.pop("fitted_model", None)
                st.session_state.pop("fitted_signature", None)
                st.session_state.regression_context = None
        except Exception:
            st.error("Could not read that file. Please check that it is a valid CSV or .xlsx workbook with a header row.")
    if st.button("Load Built-in Sample Dataset", use_container_width=True):
        st.session_state.source_data = sanitize_dataframe(load_sample_data())
        st.session_state.data_label = "Built-in supply chain & freight logistics sample"
        # Keep the sample selected across reruns even when a file remains in the uploader.
        st.session_state.uploaded_name = uploaded.name if uploaded is not None else None
        st.session_state.uploaded_token = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded is not None else None
        st.session_state.regression_context = None
        st.session_state.pop("fitted_model", None)
        st.session_state.pop("fitted_signature", None)
    st.divider()
    st.subheader("Data Cleaning")
    clean_method = st.radio("Choose a cleaning method", ["Keep as-is", "Drop rows with missing values",
                               "Fill numeric values with mean", "Fill numeric values with median"], index=0)
    st.caption("Cleaning is applied to the active dataset for this session.")
    st.divider()
    st.subheader("AI Assistant Settings")
    api_input = st.text_input("OpenAI API key (optional)", type="password",
                              help="Streamlit Secrets is checked first, then OPENAI_API_KEY, then this field.")
    if get_api_key_source(api_input) == "secrets":
        st.success("API Key Active")

source = st.session_state.source_data
df = None
if source is not None:
    candidates = formatted_numeric_columns(source)
    data_key = hashlib.sha1(str(st.session_state.get("data_label", "dataset")).encode("utf-8")).hexdigest()[:12]
    with st.sidebar:
        st.subheader("Formatted Numbers")
        if candidates:
            parse_numbers = st.checkbox("Convert detected currency/percentage strings", value=True,
                                        key=f"parse_formatted_{data_key}",
                                        help="Currency symbols and thousands separators are removed. Percentages are converted to proportions, such as 45% → 0.45.")
            st.caption("Detected: " + ", ".join(map(str, candidates)))
        else:
            parse_numbers = False
            st.caption("No currency or percentage text columns detected.")
    df = source.copy()
    if parse_numbers:
        try:
            df = parse_formatted_columns(df, candidates)
        except Exception:
            st.warning("Some formatted numbers could not be converted. Check the affected source column values and try again.")
    try:
        if clean_method == "Drop rows with missing values":
            df = df.dropna()
        elif clean_method in ("Fill numeric values with mean", "Fill numeric values with median"):
            fill = "mean" if clean_method.endswith("mean") else "median"
            numeric_cols = df.select_dtypes(include="number").columns
            if len(numeric_cols):
                df[numeric_cols] = df[numeric_cols].fillna(getattr(df[numeric_cols], fill)())
    except Exception:
        st.error("The selected cleaning option could not be applied. Choose another cleaning method or inspect the columns with missing values.")
        st.stop()

with st.sidebar:
    st.subheader("Exports")
    st.download_button("Download cleaned dataset (CSV)",
                       data=df.to_csv(index=False).encode("utf-8") if df is not None else b"",
                       file_name="cleaned_dataset.csv", mime="text/csv",
                       disabled=df is None, use_container_width=True)

tab_labels = ["📘 User Guide & Methodology", "Data Overview",
              "Exploratory Data Analysis", "Regression Modeling", "AI Data Assistant"]
if df is None or df.empty or len(df.columns) == 0:
    if df is None:
        st.info("Upload a CSV or Excel file, or load the built-in sample dataset from the sidebar. The guide is available before you load data.")
    else:
        st.warning("No usable rows or columns remain after cleaning. Upload a dataset with at least one non-empty row and column, or change the missing-data option. The guide is still available.")
    guide_tab, empty_overview, empty_eda, empty_regression, empty_assistant = st.tabs(tab_labels)
    for tab, message in [
        (empty_overview, "Load a dataset to view its structure and missing values."),
        (empty_eda, "Load a dataset to explore distributions and correlations."),
        (empty_regression, "Load a dataset to fit regression models."),
        (empty_assistant, "Load a dataset to ask the AI Assistant about its contents."),
    ]:
        with tab:
            st.info(message)
    with guide_tab:
        render_user_guide()
    st.stop()

st.caption(f"Active dataset: **{st.session_state.get('data_label', 'Dataset')}** · {len(df):,} rows × {len(df.columns)} columns")
guide_tab, overview_tab, eda_tab, regression_tab, assistant_tab = st.tabs(tab_labels)

with overview_tab:
    st.subheader("Dataset overview")
    kpis = st.columns(4)
    overview_metrics = [
        ("Total Rows", f"{len(df):,}"),
        ("Total Columns", f"{len(df.columns):,}"),
        ("Numeric Features", f"{len(df.select_dtypes(include='number').columns):,}"),
        ("Missing Cells (%)", f"{df.isna().mean().mean() * 100:.1f}%"),
    ]
    for column, (label, value) in zip(kpis, overview_metrics):
        with column.container(border=True):
            st.metric(label, value)
    preview_col, profile_col = st.columns([1.5, 1], gap="large")
    with preview_col.container(border=True):
        st.markdown("#### First 10 rows")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    with profile_col.container(border=True):
        st.markdown("#### Column profile")
        profile = pd.DataFrame({
            "Data type": df.dtypes.astype(str),
            "Missing": df.isna().sum(),
            "Missing %": (df.isna().mean() * 100).round(1),
        })
        st.dataframe(profile, use_container_width=True)

with eda_tab:
    st.subheader("Exploratory Data Analysis")
    try:
        summary = numeric_summary(df)
    except Exception:
        summary = pd.DataFrame()
        st.warning("Numeric summaries could not be calculated for these columns. Check for unsupported or malformed values.")
    categorical_cols = list(df.select_dtypes(exclude="number").columns)
    summary_col, frequency_col = st.columns(2, gap="large")
    with summary_col.container(border=True):
        st.markdown("#### Numeric summary")
        if summary.empty:
            st.info("No numeric variables are available.")
        else:
            st.dataframe(summary.round(3), use_container_width=True)
    with frequency_col.container(border=True):
        st.markdown("#### Categorical frequency counts")
        if categorical_cols:
            cat_col = st.selectbox("Categorical variable", categorical_cols)
            try:
                st.dataframe(categorical_frequencies(df, cat_col), use_container_width=True, hide_index=True)
            except Exception:
                st.warning("Frequency counts could not be displayed for this column. Try another categorical field.")
        else:
            st.info("No categorical variables are available.")
    numeric_cols = list(df.select_dtypes(include="number").columns)
    if numeric_cols:
        distribution_col, scatter_panel = st.columns(2, gap="large")
        with distribution_col.container(border=True):
            st.markdown("#### Distribution and grouped boxplot")
            dist_kind = st.radio("Plot", ["Histogram", "Boxplot"], horizontal=True, key="distribution_plot_kind")
            if dist_kind == "Histogram":
                selected_dist = st.selectbox("Numeric variable", numeric_cols, key="dist_col")
                render_chart("The histogram", distribution_figure, df[selected_dist], "Histogram")
            else:
                categorical_plot_cols = [
                    column for column in categorical_cols
                    if column not in high_cardinality_id_columns(df)
                ]
                if categorical_plot_cols:
                    x_default = next((name for name in ["Carrier", "Warehouse_Hub", "Expedited_Service"]
                                      if name in categorical_plot_cols), categorical_plot_cols[0])
                    y_default = "Shipping_Cost_USD" if "Shipping_Cost_USD" in numeric_cols else numeric_cols[0]
                    box_x, box_y = st.columns(2)
                    categorical_x = box_x.selectbox(
                        "Categorical X-axis", categorical_plot_cols,
                        index=categorical_plot_cols.index(x_default), key="boxplot_x")
                    numeric_y = box_y.selectbox(
                        "Numeric Y-axis", numeric_cols,
                        index=numeric_cols.index(y_default), key="boxplot_y")
                    render_chart("The grouped boxplot", grouped_boxplot_figure, df, categorical_x, numeric_y)
                else:
                    st.info("A grouped boxplot needs a categorical field with more than one distinct value.")
        if len(numeric_cols) >= 2:
            with scatter_panel.container(border=True):
                st.markdown("#### Relationship between variables")
                default_x = "Distance_Miles" if "Distance_Miles" in numeric_cols else numeric_cols[0]
                x_name = st.selectbox("Numeric X-axis", numeric_cols,
                                      index=numeric_cols.index(default_x), key="scatter_x")
                y_options = [column for column in numeric_cols if column != x_name]
                preferred_y = "Shipping_Cost_USD" if "Shipping_Cost_USD" in y_options else y_options[0]
                y_name = st.selectbox("Numeric Y-axis", y_options,
                                      index=y_options.index(preferred_y), key="scatter_y")
                scatter_data = df
                if len(df) > 50000:
                    scatter_data = df.sample(n=5000, random_state=340)
                    st.caption(f"Scatterplot uses a reproducible 5,000-row sample from {len(df):,} rows for faster rendering.")
                render_chart("The scatterplot", scatter_figure, scatter_data, x_name, y_name)
        st.markdown("#### Correlations")
        try:
            corr, fig = correlation_figure(df)
            corr_table, corr_plot = st.columns([1, 1.4], gap="large")
            with corr_table.container(border=True):
                st.dataframe(corr.round(3), use_container_width=True)
            with corr_plot.container(border=True):
                st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception:
            st.warning("The correlation view could not be created. Check that the selected numeric columns contain usable values.")
    else:
        st.info("No numeric variables are available for distributions or correlations.")

with regression_tab:
    st.subheader("Regression Modeling")
    all_cols = list(df.columns)
    model_col, target_col, predictors_col = st.columns([1, 1, 2], gap="large")
    with model_col.container(border=True):
        model_type = st.radio("Model type", ["OLS Linear Regression", "Logistic Regression"], horizontal=False)
    with target_col.container(border=True):
        target = st.selectbox("Target variable (Y)", all_cols, key="reg_target")
    candidate_predictors = [col for col in all_cols if col != target]
    high_cardinality = high_cardinality_id_columns(df, target)
    default_predictors = [col for col in candidate_predictors if col not in high_cardinality]
    if high_cardinality:
        with st.container(border=True):
            st.warning("Potential ID or high-cardinality columns are excluded from the default predictors: "
                       + ", ".join(map(str, high_cardinality))
                       + ". Add one manually only if it is meaningful for your analysis.")
    with predictors_col.container(border=True):
        predictors = st.multiselect("Predictor variables (X)", candidate_predictors,
                                    default=default_predictors[:min(3, len(default_predictors))])
    constant_columns = constant_predictor_columns(df, predictors)
    if constant_columns:
        st.warning("Constant or empty predictors will be dropped automatically: " + ", ".join(map(str, constant_columns)) + ".")
        predictors = [column for column in predictors if column not in constant_columns]
    estimated_terms = sum(max(1, int(df[column].nunique(dropna=True)) - 1)
                          if not pd.api.types.is_numeric_dtype(df[column]) else 1
                          for column in predictors)
    too_many_terms = estimated_terms > 250
    if too_many_terms:
        st.warning("This selection would create more than 250 encoded predictors. Remove high-cardinality columns or select fewer categories.")
    try:
        collinear = has_perfect_multicollinearity(df, predictors)
    except Exception:
        collinear = False
        st.warning("Predictor dependencies could not be checked. Try a simpler selection if the model does not fit.")
    if collinear:
        st.warning("These predictors are perfectly collinear. Remove a duplicate or redundant variable before fitting.")
    binary_target = df[target].dropna().nunique() == 2
    if model_type == "Logistic Regression":
        values = list(pd.unique(df[target].dropna()))
        if binary_target:
            st.caption(f"Binary encoding: **{values[0]} → 0**, **{values[1]} → 1**")
        else:
            st.warning(f"Logistic regression needs exactly two target values; this column has {df[target].dropna().nunique()}.")
    signature = (model_type, target, tuple(predictors), clean_method,
                 st.session_state.get("data_label"), tuple(df.shape))
    invalid_logistic = model_type == "Logistic Regression" and not binary_target
    if st.button("Fit model", type="primary",
                 disabled=(invalid_logistic or collinear or too_many_terms or not predictors)):
        try:
            model, X_model, y_model, target_labels = fit_model(df, target, predictors, model_type)
            st.session_state.regression_context = {
                "model": model_type, "target": target, "predictors": predictors,
                "n": int(model.nobs), "p_values": model.pvalues.round(5).to_dict(),
                "metrics": ({"Pseudo R-squared": float(model.prsquared), "AIC": float(model.aic),
                             "BIC": float(model.bic), "Log-Likelihood": float(model.llf)}
                            if model_type == "Logistic Regression" else
                            {"R-squared": float(model.rsquared), "Adjusted R-squared": float(model.rsquared_adj),
                             "F-statistic p-value": float(model.f_pvalue) if pd.notna(model.f_pvalue) else None,
                             "AIC": float(model.aic)})
            }
            st.session_state.fitted_model = model
            st.session_state.fitted_design = X_model
            st.session_state.fitted_target = y_model
            st.session_state.fitted_type = model_type
            st.session_state.target_labels = target_labels
            st.session_state.fitted_predictors = predictors.copy()
            training_features = X_model.drop(columns="const", errors="ignore")
            st.session_state.fitted_training_columns = training_features.columns.tolist()
            training_frame = df.loc[X_model.index, predictors].copy()
            st.session_state.fitted_predictor_metadata = build_predictor_input_metadata(
                training_frame, predictors
            )
            st.session_state.fitted_signature = signature
        except Exception as exc:
            st.error("Model could not be fit. " + friendly_model_error(exc))
    model = st.session_state.get("fitted_model")
    if model is not None and st.session_state.get("fitted_signature") == signature:
        metrics = st.session_state.regression_context["metrics"]
        st.markdown("#### Model Performance")
        metric_cols = st.columns(len(metrics))
        for col, (name, value) in zip(metric_cols, metrics.items()):
            with col.container(border=True):
                col.metric(name, "—" if value is None else f"{value:,.4f}" if isinstance(value, float) else str(value))
        st.markdown("#### Statistically significant predictors (p < 0.05)")
        try:
            sig = significant_table(model, model_type)
            coefficient_table = regression_results_table(model, model_type)
        except Exception:
            sig = pd.DataFrame(columns=["Coefficient", "Std. Error", "p-value"])
            coefficient_table = pd.DataFrame()
            st.error("The fitted model could not produce coefficient statistics. Try simplifying the predictors and refitting.")
        if sig.empty:
            st.info("No terms are statistically significant at p < 0.05.")
        else:
            st.dataframe(sig.round(4), use_container_width=True)
        st.markdown("#### Regression coefficients")
        with st.container(border=True):
            if not coefficient_table.empty:
                styled_results = coefficient_table.style.apply(
                    lambda column: ["background-color: rgba(52, 211, 153, 0.14); color: #A7F3D0; font-weight: 600" if value < 0.05 else ""
                                    for value in column], subset=["p-value"]
                ).format(precision=4)
                st.dataframe(styled_results, use_container_width=True)
            else:
                st.info("No coefficient table is available for this model.")
        if model_type == "Logistic Regression":
            st.markdown("#### Odds ratios")
            odds = pd.DataFrame({"Odds Ratio": np.exp(model.params.clip(-700, 700))})
            odds["p-value"] = model.pvalues
            st.dataframe(odds.round(4), use_container_width=True)
        with st.expander("View Raw Statistical Summary"):
            try:
                st.code(model.summary().as_text(), language=None)
            except Exception:
                st.warning("The raw statistical summary could not be generated for this fitted model.")
        st.markdown("#### Plain-English Key Findings")
        findings = []
        if model_type == "Logistic Regression":
            findings.append(f"The model's pseudo R-squared is {model.prsquared:.3f}; this describes improvement over an intercept-only model and is not directly comparable to OLS R-squared.")
        else:
            findings.append(f"The model explains {model.rsquared * 100:.1f}% of the observed variation in **{target}** (R-squared = {model.rsquared:.3f}; adjusted R-squared = {model.rsquared_adj:.3f}).")
        for term, row in sig.iterrows():
            if term == "const":
                continue
            if model_type == "Logistic Regression":
                odds_ratio = float(np.exp(np.clip(row["Coefficient"], -700, 700)))
                effect = f"{((odds_ratio - 1) * 100):.1f}% higher odds" if odds_ratio >= 1 else f"{((1 - odds_ratio) * 100):.1f}% lower odds"
                findings.append(f"**{term}**: a one-unit increase (or a change from 0 to 1 for an indicator) is associated with {effect} of **{st.session_state.target_labels[1]}** (odds ratio {odds_ratio:.3f}, p = {row['p-value']:.4g}), holding other model terms constant.")
            else:
                direction = "increase" if row["Coefficient"] > 0 else "decrease"
                findings.append(f"**{term}**: a one-unit increase (or a change from 0 to 1 for an indicator) is associated with a {abs(row['Coefficient']):.3g} {direction} in **{target}** (p = {row['p-value']:.4g}), holding other terms constant.")
        if len(findings) == 1:
            findings.append("No non-intercept predictors are statistically significant at p < 0.05.")
        with st.container(border=True):
            for finding in findings:
                st.markdown(finding)

        if not coefficient_table.empty:
            st.download_button("Download regression results (CSV)",
                               data=coefficient_table.to_csv().encode("utf-8"),
                               file_name="regression_results.csv", mime="text/csv")

        if model_type == "OLS Linear Regression":
            render_chart("The residual plot", residual_figure, model,
                         st.session_state.fitted_design, st.session_state.fitted_target)
            with st.expander("Compare with Forward Selection (AIC/BIC)"):
                criterion = st.radio("Selection criterion", ["AIC", "BIC"], horizontal=True, key="selection_criterion")
                try:
                    full_model, reduced_model, selected_terms = forward_selection(df, target, predictors, criterion)
                    comparison = pd.DataFrame([
                        {"Model": "Full", "Predictors count": len(full_model.params) - 1,
                         "Adjusted R-squared": full_model.rsquared_adj, "AIC": full_model.aic, "BIC": full_model.bic},
                        {"Model": f"Forward-selected ({criterion})", "Predictors count": len(selected_terms),
                         "Adjusted R-squared": reduced_model.rsquared_adj, "AIC": reduced_model.aic, "BIC": reduced_model.bic},
                    ]).set_index("Model")
                    st.dataframe(comparison.round(4), use_container_width=True)
                    st.caption("Selected terms: " + (", ".join(map(str, selected_terms)) if selected_terms else "intercept only"))
                except Exception:
                    st.warning("Forward selection was unavailable for this model. Check for enough complete rows and reduce redundant or high-cardinality predictors.")

        if model_type == "Logistic Regression":
            st.markdown("#### Classification diagnostics")
            threshold = st.slider("Classification threshold", 0.10, 0.90, 0.50, 0.01, key="classification_threshold")
            try:
                probabilities = np.asarray(model.predict(st.session_state.fitted_design))
                matrix, cls_metrics, fpr, tpr = classification_metrics(st.session_state.fitted_target, probabilities, threshold)
                metric_cols = st.columns(4)
                for col, name in zip(metric_cols, ["Accuracy", "Precision", "Recall", "AUC"]):
                    value = cls_metrics[name]
                    col.metric(name, f"{value:.3f}" if np.isfinite(value) else "N/A")
                labels = st.session_state.target_labels
                confusion = pd.DataFrame(matrix, index=[f"Actual {labels[0]}", f"Actual {labels[1]}"],
                                         columns=[f"Predicted {labels[0]}", f"Predicted {labels[1]}"])
                left, right = st.columns(2)
                with left:
                    st.markdown("**Confusion matrix**")
                    st.dataframe(confusion, use_container_width=True)
                with right:
                    render_chart("The ROC curve", roc_figure, fpr, tpr, cls_metrics["AUC"])
            except Exception:
                st.warning("Classification diagnostics could not be calculated. Refit with a binary outcome and usable predictors.")

    else:
        st.info("Fit a model to populate the performance cards and regression diagnostics.")

    st.markdown("#### What-If Prediction Simulator")
    active_model = st.session_state.get("fitted_model")
    model_ready = active_model is not None and st.session_state.get("fitted_signature") == signature
    if not model_ready:
        st.info("Run a regression model above to activate the What-If Prediction Simulator")
    else:
        st.caption("Enter a scenario to see the model prediction, with all other model terms held constant.")
        scenario = {}
        predictor_metadata = st.session_state.get("fitted_predictor_metadata", {})
        trained_columns = st.session_state.get("fitted_training_columns", [])
        selected_predictors = st.session_state.get("fitted_predictors", [])
        with st.form("what_if_form"):
            input_cols = st.columns(min(3, max(1, len(selected_predictors))))
            for index, column in enumerate(selected_predictors):
                metadata = predictor_metadata.get(column, {})
                with input_cols[index % len(input_cols)]:
                    if metadata.get("kind") == "numeric":
                        default = metadata.get("default", 0.0)
                        integer = metadata.get("integer", False)
                        scenario[column] = st.number_input(
                            str(column), value=default, step=1 if integer else 0.1,
                            key=f"scenario_{column}")
                    else:
                        options = metadata.get("options", [])
                        if options:
                            default = metadata.get("default")
                            index_default = options.index(default) if default in options else 0
                            scenario[column] = st.selectbox(
                                str(column), options, index=index_default,
                                key=f"scenario_{column}")
                        else:
                            st.warning(f"No usable values are available for {column}.")
                            scenario[column] = None
            predict_clicked = st.form_submit_button("Predict Outcome", type="primary")

        if predict_clicked:
            try:
                scenario_frame = pd.DataFrame([scenario])
                for column in selected_predictors:
                    metadata = predictor_metadata.get(column, {})
                    levels = metadata.get("levels")
                    if levels is not None:
                        scenario_frame[column] = pd.Categorical(
                            scenario_frame[column], categories=levels
                        )
                scenario_design = pd.get_dummies(scenario_frame, drop_first=True, dtype=float)
                if "const" in scenario_design.columns:
                    scenario_design = scenario_design.rename(columns={"const": "const_predictor"})
                scenario_design = scenario_design.apply(pd.to_numeric, errors="coerce")
                scenario_design = scenario_design.reindex(columns=trained_columns, fill_value=0.0)
                scenario_design = sm.add_constant(scenario_design, has_constant="add")
                prediction = float(active_model.predict(scenario_design)[0])
                if st.session_state.get("fitted_type") == "Logistic Regression":
                    labels = st.session_state.get("target_labels", {0: "0", 1: "1"})
                    threshold = float(st.session_state.get("classification_threshold", 0.50))
                    predicted_class = labels[1] if prediction >= threshold else labels[0]
                    probability_col, class_col = st.columns(2)
                    probability_col.metric(f"Predicted probability of {labels[1]}", f"{prediction:.1%}")
                    class_col.metric("Predicted class", str(predicted_class))
                else:
                    active_target = st.session_state.get("regression_context", {}).get("target", "outcome")
                    currency_target = any(token in str(active_target).lower()
                                          for token in ("usd", "cost", "price", "revenue", "spend"))
                    formatted_prediction = f"${prediction:,.2f}" if currency_target else f"{prediction:,.3f}"
                    st.metric(f"Predicted {active_target}", formatted_prediction)
            except Exception:
                st.warning("This prediction could not be calculated. Check the scenario inputs and refit the model if you changed its predictors.")

with assistant_tab:
    st.subheader("AI Data Assistant")
    st.caption("Ask about dataset patterns or interpret your model output in plain language.")
    api_key = resolve_api_key(api_input)
    if not api_key:
        st.info("To use the AI Data Assistant, enter an OpenAI API key in the sidebar or set the OPENAI_API_KEY environment variable.")
    else:
        for item in st.session_state.chat_messages:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])
        question = st.chat_input("Ask about the dataset or your regression results")
        if question:
            st.session_state.chat_messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        context = dataset_context(df, st.session_state.regression_context)
                        answer = ask_assistant(st.session_state.chat_messages, context, api_key)
                    except Exception as exc:
                        error_name = type(exc).__name__.lower()
                        if "authentication" in error_name:
                            answer = "Invalid OpenAI API key. Check the key in the sidebar or your OPENAI_API_KEY environment variable."
                        elif "ratelimit" in error_name:
                            answer = "The OpenAI service is rate-limiting requests. Wait a moment and try again."
                        elif "connection" in error_name or "timeout" in error_name:
                            answer = "The assistant could not connect to OpenAI. Check your internet connection and try again."
                        else:
                            answer = "The assistant request failed. Check your API key and try again in a moment."
                st.markdown(answer)
            st.session_state.chat_messages.append({"role": "assistant", "content": answer})
        if st.button("Clear chat"):
            st.session_state.chat_messages = []
            st.rerun()

with guide_tab:
    render_user_guide()
