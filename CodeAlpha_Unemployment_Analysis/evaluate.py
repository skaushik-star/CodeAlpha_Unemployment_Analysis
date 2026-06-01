import os
import json
import numpy as np
import pandas as pd             
import matplotlib.pyplot as plt# pyrefly: ignore [missing-import]
import seaborn as sns
import shap # pyrefly: ignore [missing-import]

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_preprocessing import UnemploymentPreprocessor
from src.utils import setup_logger, load_artifact

# Set matplotlib backend to Agg to avoid GUI errors
plt.switch_backend('Agg')

# Initialize logger
logger = setup_logger("evaluate", "reports/pipeline.log")

def generate_analytical_plots(df, visuals_dir):
    """Generate high-quality visualizations detailing the economic trends and COVID-19 impact."""
    logger.info("Generating COVID-19 impact and regional analytical plots.")
    
    # Ensure visuals directory exists
    os.makedirs(visuals_dir, exist_ok=True)
    
    # 1. COVID-19 Impact: Boxplot comparing Pre-COVID vs COVID-19 Lockdowns
    plt.figure(figsize=(7, 5))
    sns.boxplot(
        data=df, x='Is_Covid', y='Estimated Unemployment Rate (%)', 
        palette='Set2', hue='Is_Covid', legend=False
    )
    plt.title("Unemployment Rate Distribution: Pre-COVID vs. COVID-19 Period", fontsize=12)
    plt.xticks([0, 1], ["Pre-COVID (May 2019 - Mar 2020)", "COVID-19 (Apr 2020 - Jun 2020)"])
    plt.xlabel("Economic Period")
    plt.ylabel("Unemployment Rate (%)")
    plt.tight_layout()
    box_path = os.path.join(visuals_dir, "covid_impact_comparison.png")
    plt.savefig(box_path, dpi=100)
    plt.close()
    logger.info(f"Saved COVID impact boxplot to {box_path}")
    
    # 2. Regional Analysis: Area-wise Unemployment Rate (Rural vs Urban)
    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=df, x='Area', y='Estimated Unemployment Rate (%)', 
        palette='muted', hue='Area', legend=False, errorbar=None
    )
    plt.title("Average Unemployment Rate: Rural vs. Urban Areas", fontsize=12)
    plt.ylabel("Average Unemployment Rate (%)")
    plt.xlabel("Area Class")
    plt.tight_layout()
    area_path = os.path.join(visuals_dir, "rural_vs_urban_unemployment.png")
    plt.savefig(area_path, dpi=100)
    plt.close()
    logger.info(f"Saved area comparison barplot to {area_path}")
    
    # 3. Temporal Trend Analysis: Average Unemployment Rate over Time by Area
    monthly_trends = df.groupby(['Year', 'Month', 'Area'])['Estimated Unemployment Rate (%)'].mean().reset_index()
    monthly_trends['Date_Str'] = monthly_trends['Year'].astype(str) + '-' + monthly_trends['Month'].astype(str).str.zfill(2)
    monthly_trends = monthly_trends.sort_values('Date_Str')
    
    plt.figure(figsize=(10, 5))
    sns.lineplot(
        data=monthly_trends, x='Date_Str', y='Estimated Unemployment Rate (%)', 
        hue='Area', marker='o', palette='Set1', linewidth=2
    )
    plt.title("Temporal Trend: Monthly Average Unemployment Rate (2019 - 2020)", fontsize=12)
    plt.xlabel("Year-Month")
    plt.ylabel("Average Unemployment Rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    trend_path = os.path.join(visuals_dir, "unemployment_monthly_trends.png")
    plt.savefig(trend_path, dpi=100)
    plt.close()
    logger.info(f"Saved monthly trends lineplot to {trend_path}")
    
    # 4. Top 10 States by Unemployment Rate during COVID-19 Period
    covid_df = df[df['Is_Covid'] == True]
    top_states = covid_df.groupby('Region')['Estimated Unemployment Rate (%)'].mean().reset_index()
    top_states = top_states.sort_values(by='Estimated Unemployment Rate (%)', ascending=False).head(10)
    
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=top_states, y='Region', x='Estimated Unemployment Rate (%)', 
        palette='flare', hue='Region', legend=False
    )
    plt.title("Top 10 States with Highest Average Unemployment during COVID-19", fontsize=12)
    plt.xlabel("Average Unemployment Rate (%)")
    plt.ylabel("State / Region")
    plt.tight_layout()
    states_path = os.path.join(visuals_dir, "top_covid_impacted_states.png")
    plt.savefig(states_path, dpi=100)
    plt.close()
    logger.info(f"Saved top state barplot to {states_path}")


def evaluate_pipeline(file1="dataset/Unemployment in India.csv", file2="dataset/Unemployment_Rate_upto_11_2020.csv", model_dir="models", reports_dir="reports", visuals_dir="visuals"):
    """Evaluate regressor on test data, generate performance logs and visuals."""
    logger.info("--- Starting Unemployment Analysis Evaluation Pipeline ---")
    
    # 1. Load saved model and preprocessor objects
    try:
        model = load_artifact(os.path.join(model_dir, "best_model.pkl"))
        preprocessor_obj = load_artifact(os.path.join(model_dir, "preprocessor.pkl"))
        engineer = load_artifact(os.path.join(model_dir, "engineer.pkl"))
    except Exception as e:
        logger.error(f"Failed to load modeling artifacts. Run train.py first. Error: {e}")
        return
        
    # 2. Load and process datasets (split using the preprocessor to match train split)
    preprocessor = UnemploymentPreprocessor(file1_path=file1, file2_path=file2)
    df_raw1, df_raw2 = preprocessor.load_and_clean_raw()
    df_enriched = preprocessor.enrich_dataset()
    df_features = engineer.transform(df_enriched)
    
    # Update preprocessor with same features df
    preprocessor.df_cleaned = df_features
    X_train, X_test, y_train, y_test, _ = preprocessor.split_and_transform()
    
    # 3. Predict on test set
    y_pred = model.predict(X_test)
    
    # 4. Compute Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        "mean_absolute_error": mae,
        "mean_squared_error": mse,
        "root_mean_squared_error": rmse,
        "r2_score": r2
    }
    
    os.makedirs(reports_dir, exist_ok=True)
    metrics_path = os.path.join(reports_dir, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Saved evaluation metrics to {metrics_path}")
    
    # 5. Generate Model Evaluation Visualizations
    os.makedirs(visuals_dir, exist_ok=True)
    
    # 5a. Predicted vs Actual scatter plot
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.6, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.title("Actual vs. Predicted Unemployment Rate (%)", fontsize=12)
    plt.xlabel("Actual Unemployment Rate (%)")
    plt.ylabel("Predicted Unemployment Rate (%)")
    plt.tight_layout()
    pred_vs_act_path = os.path.join(visuals_dir, "predicted_vs_actual.png")
    plt.savefig(pred_vs_act_path, dpi=100)
    plt.close()
    
    # 5b. Residuals plot
    residuals = y_test - y_pred
    plt.figure(figsize=(7, 5))
    plt.scatter(y_pred, residuals, alpha=0.6, color='purple')
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.title("Residuals vs. Predicted Values (Error Analysis)", fontsize=12)
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals (Errors)")
    plt.tight_layout()
    residuals_path = os.path.join(visuals_dir, "residuals_plot.png")
    plt.savefig(residuals_path, dpi=100)
    plt.close()
    
    # 5c. Feature Importance plot (Random Forest Regressor)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        features = X_test.columns
        # Sort and take top 15 features for clarity
        indices = np.argsort(importances)[::-1][:15]
        
        plt.figure(figsize=(8, 5))
        sns.barplot(x=importances[indices], y=features[indices], palette="mako")
        plt.title("Top 15 Feature Importances (Random Forest Regressor)", fontsize=12)
        plt.xlabel("Relative Importance")
        plt.tight_layout()
        fi_path = os.path.join(visuals_dir, "feature_importance.png")
        plt.savefig(fi_path, dpi=100)
        plt.close()
        logger.info(f"Saved feature importance plot to {fi_path}")
        
    # 5d. SHAP Explainability Summary Plot
    logger.info("Generating SHAP summary plot for Regressor.")
    try:
        if type(model).__name__ in ["RandomForestRegressor", "DecisionTreeRegressor"]:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test)
            
            plt.figure(figsize=(8, 5))
            shap.summary_plot(shap_values, X_test, show=False)
            plt.title("SHAP Summary Plot - Unemployment Regressor Impact")
            plt.tight_layout()
            shap_path = os.path.join(visuals_dir, "shap_summary.png")
            plt.savefig(shap_path, dpi=100)
            plt.close()
            logger.info(f"Saved SHAP summary to {shap_path}")
    except Exception as e:
        logger.error(f"Error generating SHAP values: {e}")
        
    # 6. Generate COVID & Trend plots
    generate_analytical_plots(df_features, visuals_dir)
    
    print("\n--- Model Evaluation & Analytics Complete ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"R² Score (Coefficient of Determination): {r2:.4f}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Visualizations saved to: {visuals_dir}/\n")

if __name__ == "__main__":
    evaluate_pipeline()
