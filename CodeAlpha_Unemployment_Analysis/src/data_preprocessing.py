import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from src.utils import setup_logger

logger = setup_logger("data_preprocessing", "reports/pipeline.log")

class UnemploymentPreprocessor:
    """Class to clean and preprocess the two unemployment datasets, and split/scale for regression modeling."""
    
    def __init__(self, file1_path="dataset/Unemployment in India.csv", file2_path="dataset/Unemployment_Rate_upto_11_2020.csv"):
        self.file1_path = file1_path
        self.file2_path = file2_path
        self.df_raw1 = None
        self.df_raw2 = None
        self.df_cleaned = None
        self.preprocessor = None  # ColumnTransformer for encoding/scaling
        
    def load_and_clean_raw(self):
        """Load datasets, clean whitespace, drop empty rows, parse dates, and remove duplicates."""
        logger.info("Loading and cleaning raw unemployment datasets.")
        try:
            # 1. Load File 1
            self.df_raw1 = pd.read_csv(self.file1_path)
            # Strip column names
            self.df_raw1.columns = self.df_raw1.columns.str.strip()
            # Drop rows where all columns are null or Region/Date is missing
            self.df_raw1 = self.df_raw1.dropna(subset=['Region', 'Date'])
            # Clean values
            self.df_raw1['Region'] = self.df_raw1['Region'].str.strip()
            self.df_raw1['Date'] = pd.to_datetime(self.df_raw1['Date'].str.strip(), format='%d-%m-%Y')
            self.df_raw1['Frequency'] = self.df_raw1['Frequency'].str.strip()
            self.df_raw1['Area'] = self.df_raw1['Area'].str.strip()
            # Drop duplicates
            self.df_raw1 = self.df_raw1.drop_duplicates()
            logger.info(f"File 1 cleaned. Shape: {self.df_raw1.shape}")
            
            # 2. Load File 2
            self.df_raw2 = pd.read_csv(self.file2_path)
            self.df_raw2.columns = self.df_raw2.columns.str.strip()
            self.df_raw2 = self.df_raw2.dropna(subset=['Region', 'Date'])
            self.df_raw2['Region'] = self.df_raw2['Region'].str.strip()
            self.df_raw2['Date'] = pd.to_datetime(self.df_raw2['Date'].str.strip(), format='%d-%m-%Y')
            self.df_raw2['Frequency'] = self.df_raw2['Frequency'].str.strip()
            # The 7th column represents Zone and is parsed as 'Region.1' in pandas
            if 'Region.1' in self.df_raw2.columns:
                self.df_raw2['Zone'] = self.df_raw2['Region.1'].str.strip()
                self.df_raw2 = self.df_raw2.drop(columns=['Region.1'])
            else:
                self.df_raw2['Zone'] = 'Unknown'
            # Drop duplicates
            self.df_raw2 = self.df_raw2.drop_duplicates()
            logger.info(f"File 2 cleaned. Shape: {self.df_raw2.shape}")
            
            return self.df_raw1, self.df_raw2
            
        except Exception as e:
            logger.error(f"Error loading and cleaning raw datasets: {e}")
            raise e

    def enrich_dataset(self):
        """Enrich File 1 (detailed Rural/Urban split) with geographic Zone, Longitude, and Latitude from File 2."""
        if self.df_raw1 is None or self.df_raw2 is None:
            self.load_and_clean_raw()
            
        logger.info("Enriching primary dataset with coordinates and zone mappings.")
        
        # Build mapping from File 2
        # Use average coordinates and first zone entry for each state
        mapping_df = self.df_raw2.groupby('Region').agg({
            'Zone': 'first',
            'longitude': 'mean',
            'latitude': 'mean'
        }).reset_index()
        
        # Merge mappings with File 1
        self.df_cleaned = pd.merge(self.df_raw1, mapping_df, on='Region', how='left')
        
        # Fill missing values for states not in File 2 (if any)
        # Check for nulls in Zone and fill
        self.df_cleaned['Zone'] = self.df_cleaned['Zone'].fillna('Unknown')
        self.df_cleaned['longitude'] = self.df_cleaned['longitude'].fillna(self.df_cleaned['longitude'].mean())
        self.df_cleaned['latitude'] = self.df_cleaned['latitude'].fillna(self.df_cleaned['latitude'].mean())
        
        # Check column datatypes
        self.df_cleaned['Estimated Unemployment Rate (%)'] = pd.to_numeric(self.df_cleaned['Estimated Unemployment Rate (%)'])
        self.df_cleaned['Estimated Employed'] = pd.to_numeric(self.df_cleaned['Estimated Employed'])
        self.df_cleaned['Estimated Labour Participation Rate (%)'] = pd.to_numeric(self.df_cleaned['Estimated Labour Participation Rate (%)'])
        
        logger.info(f"Dataset enriched. Shape: {self.df_cleaned.shape}")
        return self.df_cleaned

    def split_and_transform(self, test_size=0.2, random_state=42):
        """Perform train-test split and encode/scale for modeling."""
        if self.df_cleaned is None:
            self.enrich_dataset()
            
        logger.info("Splitting data and applying preprocessing transforms (One-Hot encoding & scaling).")
        
        # Define features and target
        X = self.df_cleaned[['Region', 'Area', 'Zone', 'Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Year', 'Month']]
        y = self.df_cleaned['Estimated Unemployment Rate (%)']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Preprocessing columns: One-Hot encode categorical, scale numeric
        categorical_features = ['Region', 'Area', 'Zone']
        numeric_features = ['Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Year', 'Month']
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
            ]
        )
        
        X_train_transformed = self.preprocessor.fit_transform(X_train)
        X_test_transformed = self.preprocessor.transform(X_test)
        
        # Get column names for the transformed DataFrame
        cat_encoder = self.preprocessor.named_transformers_['cat']
        encoded_cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
        feature_names = numeric_features + encoded_cat_names
        
        X_train_df = pd.DataFrame(X_train_transformed, columns=feature_names)
        X_test_df = pd.DataFrame(X_test_transformed, columns=feature_names)
        
        return X_train_df, X_test_df, y_train, y_test, self.preprocessor
