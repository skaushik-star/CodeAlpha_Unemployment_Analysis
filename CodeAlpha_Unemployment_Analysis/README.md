# 📈 Unemployment Analysis in India - Economic Analysis & Predictive Dashboard

[![Internship Task](https://img.shields.io/badge/CodeAlpha-Data%20Science%20Internship-purple.svg)](https://codealpha.tech/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Model Variance Explained](https://img.shields.io/badge/R2--Score-69.41%25-green.svg)](#performance)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end economic research and predictive analysis application built for the CodeAlpha Data Science Internship. This project combines geographic, temporal, and demographic splits to analyze India's unemployment trends from mid-2019 through late 2020. The project includes a thorough exploratory data analysis (EDA), a detailed economic report on the impact of COVID-19 lockdowns, a machine learning regressor (Random Forest) predicting the unemployment rate, and a premium data-visualization Flask dashboard.

---

## 📂 Project Structure

```
CodeAlpha_Unemployment_Analysis/
├── dataset/
│   ├── Unemployment in India.csv    # Raw split (Rural/Urban) dataset
│   ├── Unemployment_Rate_upto_11_2020.csv # Raw zone/coordinate dataset
│   └── Unemployment_Cleaned_Enriched.csv # Preprocessed unified dataset
├── notebooks/
│   └── eda_and_modeling.ipynb       # Jupyter Notebook for interactive exploration
├── src/
│   ├── data_preprocessing.py        # Cleans, deduplicates, and enriches datasets
│   ├── feature_engineering.py       # Extracts temporal features and COVID flags
│   ├── train.py                     # Regressor grid search training (5-Fold CV)
│   ├── evaluate.py                  # Evaluation metrics & COVID impact visuals
│   └── utils.py                     # Pickler and logger helpers
├── models/
│   ├── best_model.pkl               # Serialized Random Forest regressor
│   ├── preprocessor.pkl             # Fitted ColumnTransformer (scaling & encoding)
│   └── engineer.pkl                 # Feature engineering indicator object
├── reports/
│   ├── evaluation_metrics.json      # Final regression error metrics
│   ├── hyperparameter_tuning_results.json # Tuning results for Ridge, DT, RF
│   ├── pipeline.log                 # Standard pipeline execution logs
│   ├── project_report.md            # Detailed internship report
│   ├── methodology.md               # Preprocessing & modeling methodology
│   ├── results_and_discussion.md   # Discussion of trends, COVID-19 & SHAP plots
│   └── future_scope.md              # Long-term scalability plans
├── visuals/
│   ├── covid_impact_comparison.png  # Pre-COVID vs COVID-19 distribution comparison
│   ├── rural_vs_urban_unemployment.png # Area-wise average unemployment rate
│   ├── unemployment_monthly_trends.png # Temporal line chart of rates (2019-2020)
│   ├── top_covid_impacted_states.png # Top 10 states by average unemployment during COVID
│   ├── predicted_vs_actual.png      # Scatter plot of actual vs predicted rates
│   ├── residuals_plot.png           # Residuals vs predicted rate (error analysis)
│   ├── feature_importance.png       # Model feature importance bar chart
│   └── shap_summary.png             # SHAP values summary plot
├── templates/
│   └── index.html                   # HTML frontend dashboard
├── static/
│   ├── css/
│   │   └── style.css                # Premium glassmorphic dashboard stylesheet
│   └── js/
│       └── main.js                  # AJAX predictor & tab switcher
├── app.py                           # Flask server serving frontend, assets & predict API
├── train.py                         # Root train script
├── evaluate.py                      # Root evaluation script
├── predict.py                       # CLI interface for instant predictions
├── requirements.txt                 # Project dependencies
└── README.md                        # Project documentation
```

---

## ⚡ Quick Start

### 1. Installation
Clone the repository and install the dependencies inside a virtual environment:
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 2. Run the Pipelines
To clean and merge the datasets, engineer temporal/COVID features, and train the regressors:
```bash
python train.py
```

To evaluate the model, calculate regression error metrics, and generate the analytical charts:
```bash
python evaluate.py
```

### 3. Run Inference via CLI
You can test the prediction pipeline directly from your terminal:
```bash
# Interactive Mode
python predict.py

# CLI Arguments Mode
python predict.py --region "Andhra Pradesh" --area "Rural" --zone "South" --employed 12000000 --participation 43.5 --year 2020 --month 5
```

### 4. Deploy the Flask Web Application
To run the dashboard locally:
```bash
python app.py
```
Open [http://localhost:5002](http://localhost:5002) in your browser.

---

## 📊 Analytical Insights (EDA & Results)

### COVID-19 Lockdown Impact
- During the pre-COVID period (May 2019 - March 2020), the average unemployment rate was **9.47%**.
- Following the lockdown implementation (April 2020 - June 2020), the average unemployment rate skyrocketed to **22.58%**, representing an **increase of over 138%**.
- Puducherry, Jharkhand, Bihar, and Tamil Nadu experienced the highest spikes in unemployment, with Puducherry peaking at **76.74%** in April 2020.

### Demographic & Regional Trends
- **Urban centers** displayed higher average unemployment rates (**13.06%**) compared to **rural areas** (**10.32%**) due to the structural nature of urban service industries and informal labor absorption in agriculture.
- Geographic zoning shows that the **North** and **East** zones of India registered the highest spikes during lockdowns, while the **West** and **South** recovered faster.

---

## 🤖 Predictive Modeling Performance

Our predictive pipeline uses state, area, zone, calendar parameters, employed counts, and labour participation rate to forecast the unemployment rate:

- **Optimal Model**: Random Forest Regressor (tuned with `n_estimators=200`, `max_depth=None`).
- **Mean Absolute Error (MAE)**: **3.71%** (meaning predictions deviate from actual rates by an average of only 3.71%).
- **R² Score (Variance Explained)**: **69.41%**.

---

## 🏆 Portfolio Assets
Detailed documentation files are available in the [reports/](reports/) directory:
- [Methodology](reports/methodology.md): Preprocessing splits, dataset merging, and Random Forest tuning details.
- [Results & Discussion](reports/results_and_discussion.md): Analysis of COVID impact, urban-rural dynamics, and diagnostics.
- [Project Report](reports/project_report.md): Technical consolidated internship report.
- [Video Script](reports/video_script.txt): Presentation script.
- [Resume & LinkedIn Material](reports/resume_points.txt): Ready-to-copy LinkedIn posts and ATS-friendly resume bullets.
