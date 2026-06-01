import pandas as pd
from src.utils import setup_logger

logger = setup_logger("feature_engineering", "reports/pipeline.log")

class UnemploymentFeatureEngineer:
    """Class to perform feature engineering on the Unemployment datasets, adding temporal and COVID-19 indicators."""
    
    def __init__(self, covid_threshold_date="2020-04-01"):
        self.covid_threshold_date = pd.to_datetime(covid_threshold_date)
        
    def transform(self, df):
        """Add temporal features and COVID-19 flag based on the Date column."""
        logger.info("Applying feature engineering to unemployment dataset.")
        df_new = df.copy()
        
        # Ensure Date is datetime type
        df_new['Date'] = pd.to_datetime(df_new['Date'])
        
        # Temporal features
        df_new['Year'] = df_new['Date'].dt.year
        df_new['Month'] = df_new['Date'].dt.month
        df_new['Quarter'] = df_new['Date'].dt.quarter
        
        # COVID-19 lockdown indicator
        df_new['Is_Covid'] = df_new['Date'] >= self.covid_threshold_date
        
        logger.info("Added temporal features (Year, Month, Quarter) and Is_Covid flag.")
        return df_new
