# Results and Discussion - India Unemployment Economic Analysis

## 1. COVID-19 Economic Shock Analysis
Our analysis of the pre-COVID and lockdown distributions highlights the severe labor market impact of the pandemic:
- **Baseline Rate**: The average unemployment rate prior to April 2020 was **9.47%**.
- **Lockdown Peak**: The average unemployment rate from April 2020 to June 2020 surged to **22.58%**. This increase of **131.1%** reflects the immediate effect of workplace closures and economic shutdown.
- **State-level Variations**: Puducherry (**76.74%** in April 2020), Jharkhand (**59.23%** in May 2020), and Tamil Nadu (**49.83%** in April 2020) experienced the most severe labor market disruptions.

---

## 2. Demographic Disparities (Rural vs. Urban)
The rural-urban analysis reveals key insights:
- **Urban Areas**: Registered an average unemployment rate of **13.06%** over the entire observation window. The higher rate in urban areas is due to a reliance on formal service industries, retail, and manufacturing, which could not operate during lockdowns.
- **Rural Areas**: Registered a lower average rate of **10.32%**. Rural labor markets are heavily dependent on agriculture, which was declared an "essential service" and exempted from severe lockdown restrictions, absorbing surplus urban return-migrants.

---

## 3. Regression Model Performance & Diagnostics
The Random Forest Regressor fits the unemployment rate with an $R^2$ of **69.41%** on the test set:
- **Mean Absolute Error (MAE)**: **3.71%**
- **Residuals Analysis**: Residuals (`visuals/residuals_plot.png`) are evenly distributed around zero, showing no severe heteroscedasticity. However, the model slightly underpredicts extreme outliers (unemployment rates above 50%), which is a common limitation of tree-based bagging regressors.

---

## 4. Feature Importance & SHAP Interpretability
SHAP analysis identifies the primary drivers of predicted unemployment rates:
- **Labour Participation Rate (%)**: A higher labor participation rate corresponds to higher predicted unemployment rates under contraction conditions, reflecting a larger active labor pool chasing fewer available jobs.
- **Employed Counts**: High numbers of employed workers strongly decrease predicted unemployment rates, acting as a negative pressure on the model.
- **Year & Month**: The year 2020 and months corresponding to the lockdown (April-June) have large positive SHAP values, showing that the temporal period itself acted as a strong positive driver for unemployment predictions.
