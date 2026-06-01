# Preprocessing & Modeling Methodology - Unemployment Analysis

## 1. Data Cleaning & Integration
- **Null Value Removal**: The raw dataset `Unemployment in India.csv` contained 28 completely blank rows (values split by commas like `,,,,,`). These rows were programmatically removed.
- **Deduplication**: 27 duplicate rows were identified and removed to avoid statistical bias during modeling.
- **Whitespace Normalization**: Whitespace characters were stripped from text fields (e.g. state names and the frequency column) to standardise keys.
- **Date Standardization**: String dates were converted to pandas datetime format:
  ```python
  df['Date'] = pd.to_datetime(df['Date'].str.strip(), format='%d-%m-%Y')
  ```
- **Geographic Enrichment**: Longitude, latitude, and geographic zone mappings were extracted from `Unemployment_Rate_upto_11_2020.csv` and left-joined to `Unemployment in India.csv` based on the State name (`Region`).

---

## 2. Feature Engineering & Preprocessing
- **Temporal Extraction**: `Year`, `Month`, and `Quarter` were extracted from the `Date` column.
- **Lockdown Indicator**: A boolean flag `Is_Covid` was created:
  $$Is\_Covid = (Date \ge \text{"2020-04-01"})$$
- **Column Transformer Pipeline**:
  - **Numerical columns** (`Estimated Employed`, `Estimated Labour Participation Rate (%)`, `Year`, `Month`) were scaled using a `StandardScaler`.
  - **Categorical columns** (`Region`, `Area`, `Zone`) were encoded using `OneHotEncoder`, generating binary dummy indicators. Unknown categorical inputs at inference time are handled via `handle_unknown='ignore'`.

---

## 3. Modeling & Hyperparameter Grid
A 5-fold cross-validation grid search was conducted on the training set (80% split) using negative Mean Absolute Error (MAE) as the target optimization metric.

| Model Family | Hyperparameters Tuned | Optimized Parameters |
| :--- | :--- | :--- |
| **Random Forest Regressor** | `n_estimators`: [50, 100, 200]<br>`max_depth`: [3, 5, 10, None]<br>`min_samples_split`: [2, 5] | `n_estimators=200`<br>`max_depth=None`<br>`min_samples_split=2` |
| **Decision Tree Regressor** | `max_depth`: [3, 5, 10, None]<br>`min_samples_split`: [2, 5, 10]<br>`min_samples_leaf`: [1, 2, 4] | `max_depth=10`<br>`min_samples_leaf=1`<br>`min_samples_split=2` |
| **Ridge Regression** | `alpha`: [0.1, 1.0, 10.0, 100.0] | `alpha=1.0` |

The Random Forest Regressor achieved the lowest CV Mean Absolute Error of **3.65%** and was selected as the production estimator.
