"""
Data Preprocessing Module
Handles loading, cleaning, and preparing sepsis detection data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SepsisDataPreprocessor:
    """Preprocesses sepsis patient data for ML model training"""
    
    def __init__(self, filepath, test_size=0.2, random_state=42):
        """
        Initialize preprocessor
        
        Args:
            filepath: Path to the patients.csv file
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
        """
        self.filepath = filepath
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names = None
        
    def load_data(self):
        """Load the dataset from CSV"""
        logger.info(f"Loading data from {self.filepath}")
        df = pd.read_csv(self.filepath)
        logger.info(f"Loaded {len(df)} records")
        return df
    
    def engineer_features(self, df):
        """
        Create additional features from raw data
        
        Args:
            df: Input dataframe
            
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Aggregate features per patient
        patient_groups = df.groupby('Patient_ID')
        
        # Calculate statistics over time for each patient
        agg_features = patient_groups.agg({
            'HR': ['mean', 'std', 'min', 'max'],
            'O2Sat': ['mean', 'std', 'min'],
            'Temp': ['mean', 'max'],
            'SBP': ['mean', 'std', 'min'],
            'MAP': ['mean', 'std'],
            'Resp': ['mean', 'max'],
            'WBC': ['mean', 'max'],
            'Lactate': ['mean', 'max'],
            'Creatinine': ['mean', 'max'],
            'BUN': ['mean', 'max'],
            'Glucose': ['mean', 'std'],
            'ICULOS': 'max'
        }).reset_index()
        
        # Flatten column names
        agg_features.columns = ['_'.join(col).strip('_') for col in agg_features.columns.values]
        
        # Get the target (last SepsisLabel for each patient)
        target = patient_groups['SepsisLabel'].last().reset_index()
        target.columns = ['Patient_ID', 'SepsisLabel']
        
        # Merge features with target
        final_df = agg_features.merge(target, on='Patient_ID')
        
        logger.info(f"Engineered features: {final_df.shape[1]-2} features created")
        return final_df
    
    def clean_data(self, df):
        """
        Clean and prepare data
        
        Args:
            df: Input dataframe
            
        Returns:
            Cleaned dataframe
        """
        logger.info("Cleaning data...")
        
        # Remove Patient_ID for modeling
        if 'Patient_ID' in df.columns:
            df = df.drop('Patient_ID', axis=1)
        
        # Separate features and target
        X = df.drop('SepsisLabel', axis=1)
        y = df['SepsisLabel']
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Handle missing values
        X_imputed = self.imputer.fit_transform(X)
        X = pd.DataFrame(X_imputed, columns=self.feature_names)
        
        logger.info(f"Data cleaned: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y
    
    def split_and_scale(self, X, y):
        """
        Split data into train/test sets and scale features
        
        Args:
            X: Features
            y: Target
            
        Returns:
            X_train, X_test, y_train, y_test (scaled)
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y
        )
        
        logger.info(f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        logger.info(f"Class distribution - Train: {y_train.value_counts().to_dict()}")
        logger.info(f"Class distribution - Test: {y_test.value_counts().to_dict()}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame for easier handling
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=self.feature_names)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=self.feature_names)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def prepare_data(self):
        """
        Complete data preparation pipeline
        
        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        # Load data
        df = self.load_data()
        
        # Engineer features (aggregate time series per patient)
        df_processed = self.engineer_features(df)
        
        # Clean data
        X, y = self.clean_data(df_processed)
        
        # Split and scale
        X_train, X_test, y_train, y_test = self.split_and_scale(X, y)
        
        logger.info("Data preparation complete!")
        return X_train, X_test, y_train, y_test, self.feature_names
