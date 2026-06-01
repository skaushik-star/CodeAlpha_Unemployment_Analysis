import os
import json
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from src.data_preprocessing import UnemploymentPreprocessor
from src.feature_engineering import UnemploymentFeatureEngineer
from src.utils import setup_logger, save_artifact

# Initialize logger
logger = setup_logger("train", "reports/pipeline.log")

def train_pipeline(file1="dataset/Unemployment in India.csv", file2="dataset/Unemployment_Rate_upto_11_2020.csv", model_dir="models", reports_dir="reports"):
    """Execute training pipeline: clean, engineer features, split, tune regressors, and save artifacts."""
    logger.info("--- Starting Unemployment Analysis Training Pipeline ---")
    
    # 1. Initialize preprocessing and feature engineering
    preprocessor = UnemploymentPreprocessor(file1_path=file1, file2_path=file2)
    engineer = UnemploymentFeatureEngineer()
    
    # Load and clean datasets
    df_raw1, df_raw2 = preprocessor.load_and_clean_raw()
    
    # Enrich Primary Dataset
    df_enriched = preprocessor.enrich_dataset()
    
    # Apply feature engineering
    df_features = engineer.transform(df_enriched)
    
    # Save the cleaned dataset for EDA/Flask dashboards
    cleaned_data_path = os.path.join("dataset", "Unemployment_Cleaned_Enriched.csv")
    df_features.to_csv(cleaned_data_path, index=False)
    logger.info(f"Saved cleaned and enriched dataset to {cleaned_data_path}")
    
    # Update preprocessor object's enriched df to match
    preprocessor.df_cleaned = df_features
    
    # Split and transform
    X_train, X_test, y_train, y_test, col_transformer = preprocessor.split_and_transform()
    
    # 2. Define regressors and parameter grids
    model_configs = {
        "Linear_Regression": {
            "model": Ridge(),
            "params": {
                "alpha": [0.1, 1.0, 10.0, 100.0]
            }
        },
        "Decision_Tree_Regressor": {
            "model": DecisionTreeRegressor(random_state=42),
            "params": {
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4]
            }
        },
        "Random_Forest_Regressor": {
            "model": RandomForestRegressor(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5]
            }
        }
    }
    
    best_models = {}
    tuning_results = {}
    
    # 3. Fit GridSearch over configs
    logger.info("Starting regressor tuning via GridSearchCV (5-Fold CV)...")
    for name, config in model_configs.items():
        logger.info(f"Tuning {name}...")
        try:
            grid_search = GridSearchCV(
                estimator=config["model"],
                param_grid=config["params"],
                cv=5,
                scoring="neg_mean_absolute_error", # target MAE optimization
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_train, y_train)
            
            best_model = grid_search.best_estimator_
            # Convert negative MAE back to positive
            best_score = -grid_search.best_score_
            best_params = grid_search.best_params_
            
            best_models[name] = {
                "model": best_model,
                "cv_mae": best_score,
                "params": best_params
            }
            
            tuning_results[name] = {
                "best_cv_mae": float(best_score),
                "best_params": best_params
            }
            logger.info(f"Finished {name}. Best CV MAE: {best_score:.4f} with params: {best_params}")
            
        except Exception as e:
            logger.error(f"Error training {name}: {e}")
            
    # 4. Select the best model (lowest CV MAE)
    best_model_name = min(best_models, key=lambda k: best_models[k]["cv_mae"])
    best_config = best_models[best_model_name]
    logger.info(f"Best Regressor Selected: {best_model_name} with CV MAE of {best_config['cv_mae']:.4f}")
    
    # 5. Save artifacts
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    save_artifact(best_config["model"], os.path.join(model_dir, "best_model.pkl"))
    save_artifact(col_transformer, os.path.join(model_dir, "preprocessor.pkl"))
    save_artifact(engineer, os.path.join(model_dir, "engineer.pkl"))
    logger.info("Saved best model, ColumnTransformer, and FeatureEngineer to models directory.")
    
    # Save tuning results
    results_path = os.path.join(reports_dir, "hyperparameter_tuning_results.json")
    with open(results_path, "w") as f:
        json.dump(tuning_results, f, indent=4)
    logger.info(f"Hyperparameter tuning results saved to {results_path}")
    
    print("\n--- Training Pipeline Complete ---")
    print(f"Best Regressor Model: {best_model_name}")
    print(f"Best CV Mean Absolute Error (MAE): {best_config['cv_mae']:.4f}")
    print(f"Tuning results report saved to: {results_path}\n")

if __name__ == "__main__":
    train_pipeline()
