# Technical Internship Report: India Unemployment Economic Analysis

## 1. Executive Summary
This project presents an economic analysis and machine learning pipeline to investigate unemployment rates in India from May 2019 to October 2020. The primary goals were to perform exploratory data analysis on regional, temporal, and demographic patterns, measure the direct impact of the COVID-19 pandemic and national lockdowns on the labor market, and build a regressor to predict the expected unemployment rate based on workforce metrics.

The optimal model trained was a **Random Forest Regressor**, which achieved a **Mean Absolute Error (MAE) of 3.71%** and explained **69.41% of variance (R²)** on independent test data. The resulting web dashboard renders economic charts (COVID comparison, monthly trends, rural-urban divisions) alongside an interactive prediction form for policy testing.

---

## 2. Business & Economic Objective
Unemployment is a key indicator of economic health. Large-scale labor disruptions, such as those caused by the COVID-19 lockdowns, have profound social and economic consequences. Analyzing unemployment dynamics assists policy-makers and economists in:
- Identifying highly vulnerable states and demographic groups (rural vs. urban).
- Allocating direct economic relief and public works programs.
- Forecasting workforce requirements and designing long-term labor policies.

---

## 3. Dataset Characteristics & Enrichment
We combined two datasets:
1. `Unemployment in India.csv` (740 clean rows): Detailed tracking of estimated employed counts, unemployment rates, and labour participation rates split by State (`Region`) and Area (`Rural` or `Urban`).
2. `Unemployment_Rate_upto_11_2020.csv` (267 clean rows): State-level tracking that includes geographic coordinates (latitude, longitude) and regional zones (`North`, `South`, `East`, `West`, `Northeast`).

**Enrichment Step**: Mappings of `Zone`, `longitude`, and `latitude` were extracted from the second dataset and merged into the primary dataset by matching state names, creating a single unified database with geographic attributes.

---

## 4. Key Economic Insights
- **COVID-19 Lockdown Shock**: The national lockdowns caused an immediate, massive surge in unemployment. Average unemployment increased from **9.47%** pre-COVID to **22.58%** during the lockdowns, with Puducherry reaching a maximum of **76.74%** in April 2020.
- **Urban vs. Rural Splits**: Urban areas displayed consistently higher unemployment rates (average **13.06%**) compared to rural areas (average **10.32%**), reflecting the flexibility of informal agricultural labor compared to urban service sectors.
- **Labour Participation Rate**: Labor participation rates fell significantly during the peak lockdown months (April-May 2020) and recovered gradually, highlighting a temporary labor force withdrawal.

---

## 5. Machine Learning Modeling
We trained regressors to predict the **Estimated Unemployment Rate (%)** based on inputs: Region, Area, Zone, Estimated Employed, Estimated Labour Participation Rate (%), Year, and Month.
- **Optimal Regressor**: Random Forest Regressor (Tuned with 200 estimators).
- **Evaluation Scores**:
  - Mean Absolute Error (MAE): **3.71%**
  - Root Mean Squared Error (RMSE): **5.97%**
  - R² Score: **69.41%**
- SHAP explainability analysis indicates that **Estimated Labour Participation Rate (%)** and **Estimated Employed** counts are the most important numeric drivers of predicted rates, followed by temporal variables (`Month` and `Year`).
