# BSAN 340 Analytics Toolbox

A Streamlit application for business-focused exploratory data analysis and regression modeling. It is designed for students and instructors who want to move from a spreadsheet or CSV to clear statistical summaries, diagnostics, and plain-English interpretation.

## Features

- Upload CSV and Excel `.xlsx` files, or load the built-in 500-row synthetic supply chain and freight dataset.
- Automatically trims column-name whitespace, removes completely empty rows and columns, and detects currency/percentage text for optional numeric conversion.
- Inspect data shape, types, missingness, and a 10-row preview.
- Explore numeric summaries, categorical frequencies, distributions, scatterplots with linear trendlines, and correlation matrices.
- Fit OLS linear or binary logistic regression with categorical predictors encoded as indicator variables.
- Review fit metrics, significant predictors, odds ratios, residual and classification diagnostics, AIC/BIC forward selection, and what-if predictions.
- Ask questions about the active dataset or model using the optional OpenAI-powered data assistant.
- Read the built-in **User Guide & Methodology** tab for a walkthrough, metric explanations, and the sample data dictionary.
- Download the cleaned dataset and regression coefficients as CSV files.

## Supported files

| Format | Extension | Notes |
| --- | --- | --- |
| Comma-separated values | `.csv` | The first row is treated as the header. UTF-8 and common Windows encodings are supported. |
| Excel workbook | `.xlsx` | The first worksheet is loaded. |

Uploaded files are cached by Streamlit for repeated reads and are not added to the project folder or repository. Avoid uploading confidential data to a publicly accessible deployment.

## Project layout

```text
.
├── app.py                 # Streamlit user interface and application flow
├── ai_assistant.py        # OpenAI key resolution and assistant calls
├── data_utils.py          # Cached upload loading, sanitization, and number parsing
├── eda.py                 # EDA tables and charts
├── regression.py          # Regression fitting, diagnostics, and guardrails
├── sample_data.py         # Reproducible sample loader and generator (seed 42)
├── sample_freight_logistics.csv # Built-in 500-row logistics dataset with 12 predictor missings
├── requirements.txt       # Pinned direct dependencies
└── .streamlit/
    └── config.toml        # Dark theme and Streamlit appearance
```

## Run locally

Python 3.9–3.12 is supported by the pinned dependency set; Python 3.12 is recommended for a new deployment. From the project root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and launch the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints the local address, usually `http://localhost:8501`.

## OpenAI API key

The AI assistant is optional. Without a key, all other features remain available. The app resolves keys in this order:

1. `OPENAI_API_KEY` in Streamlit Secrets.
2. The `OPENAI_API_KEY` environment variable.
3. The password field in the app sidebar.

For local development, create `.streamlit/secrets.toml` (this file is ignored by Git) with:

```toml
OPENAI_API_KEY = "paste-your-key-here"
```

Alternatively, set the environment variable before starting Streamlit:

```bash
export OPENAI_API_KEY="paste-your-key-here"  # macOS / Linux
```

Do not commit `.streamlit/secrets.toml`, `.env` files, or API keys to a public repository.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository. Keep `.streamlit/secrets.toml` and other credentials out of the repository.
2. In Streamlit Community Cloud, create a new app and select the repository, branch, and `app.py` as the main file. Choose Python 3.12 to match the pinned scientific Python wheels.
3. Deploy. Community Cloud installs the pinned packages from `requirements.txt` and reads the visual theme from `.streamlit/config.toml`.
4. To enable the assistant, open the app's **Settings → Secrets** and add:

   ```toml
   OPENAI_API_KEY = "paste-your-key-here"
   ```

5. Save the Secrets settings and restart the deployed app. A green **API Key Active** badge appears when the key is loaded from Streamlit Secrets.

The application can be used without configuring an OpenAI key.

For platform-specific details, see Streamlit's [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [Secrets management guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Statistical notes

- OLS models require a numeric outcome. Logistic models require exactly two observed outcome classes.
- Constant predictors are removed; perfectly collinear or excessively wide encoded designs are blocked with guidance.
- Regression metrics and classification diagnostics are computed on the complete rows used to fit the model. They are in-sample results, not holdout validation estimates.
- The built-in freight dataset is synthetic. Its relationships are for demonstrating analysis workflows and should not be treated as real business evidence.
