"""
Explainability Module
Implements SHAP and LIME for model interpretability
"""

import shap
import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelExplainer:
    """Provides explainability analysis using SHAP and LIME"""
    
    def __init__(self, model, X_train, feature_names):
        """
        Initialize explainer
        
        Args:
            model: Trained ML model
            X_train: Training data for baseline
            feature_names: List of feature names
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.shap_explainer = None
        self.lime_explainer = None
        self.shap_values = None
        
    def initialize_shap(self, sample_size=100):
        """
        Initialize SHAP explainer
        
        Args:
            sample_size: Number of samples for background dataset
        """
        logger.info("Initializing SHAP explainer...")
        
        # Use a sample of training data as background
        if len(self.X_train) > sample_size:
            background = shap.sample(self.X_train, sample_size, random_state=42)
        else:
            background = self.X_train
        
        # Create TreeExplainer for tree-based models
        self.shap_explainer = shap.TreeExplainer(self.model)
        logger.info("SHAP explainer initialized")
    
    def compute_shap_values(self, X_test, sample_size=None):
        """
        Compute SHAP values for test data
        
        Args:
            X_test: Test data
            sample_size: Maximum number of samples to explain
            
        Returns:
            SHAP values
        """
        if self.shap_explainer is None:
            self.initialize_shap()
        
        logger.info("Computing SHAP values...")
        
        # Limit sample size if specified
        if sample_size and len(X_test) > sample_size:
            X_explain = X_test.sample(n=sample_size, random_state=42)
        else:
            X_explain = X_test
        
        # Compute SHAP values
        self.shap_values = self.shap_explainer.shap_values(X_explain)
        
        logger.info(f"SHAP values computed for {len(X_explain)} samples")
        return self.shap_values, X_explain
    
    def get_global_shap_importance(self):
        """
        Get global feature importance from SHAP values
        
        Returns:
            DataFrame with feature importance
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not computed. Call compute_shap_values() first.")
        
        # Calculate mean absolute SHAP values
        importance = np.abs(self.shap_values).mean(axis=0)
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def initialize_lime(self, mode='classification'):
        """
        Initialize LIME explainer
        
        Args:
            mode: 'classification' or 'regression'
        """
        logger.info("Initializing LIME explainer...")
        
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(self.X_train),
            feature_names=self.feature_names,
            mode=mode,
            discretize_continuous=True,
            random_state=42
        )
        
        logger.info("LIME explainer initialized")
    
    def explain_instance_lime(self, instance, num_features=10):
        """
        Explain a single prediction using LIME
        
        Args:
            instance: Single data instance to explain
            num_features: Number of top features to show
            
        Returns:
            LIME explanation object
        """
        if self.lime_explainer is None:
            self.initialize_lime()
        
        # Convert to numpy array if needed
        if isinstance(instance, pd.Series) or isinstance(instance, pd.DataFrame):
            instance = instance.values.flatten()
        
        # Get explanation
        explanation = self.lime_explainer.explain_instance(
            data_row=instance,
            predict_fn=self.model.predict_proba,
            num_features=num_features
        )
        
        return explanation
    
    def get_shap_summary_stats(self):
        """
        Get summary statistics from SHAP values
        
        Returns:
            Dictionary with SHAP analysis
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not computed. Call compute_shap_values() first.")
        
        importance_df = self.get_global_shap_importance()
        
        stats = {
            'top_10_features': importance_df.head(10).to_dict('records'),
            'mean_abs_shap': float(np.abs(self.shap_values).mean()),
            'max_shap_impact': float(np.abs(self.shap_values).max()),
            'feature_importance_distribution': {
                'mean': float(importance_df['importance'].mean()),
                'std': float(importance_df['importance'].std()),
                'median': float(importance_df['importance'].median())
            }
        }
        
        logger.info("SHAP summary statistics computed")
        return stats
    
    def explain_prediction(self, instance, instance_index=0):
        """
        Provide comprehensive explanation for a single prediction
        
        Args:
            instance: Data instance to explain
            instance_index: Index of the instance
            
        Returns:
            Dictionary with multiple explanation perspectives
        """
        # Get prediction
        if hasattr(instance, 'values'):
            instance_array = instance.values.reshape(1, -1)
        else:
            instance_array = np.array(instance).reshape(1, -1)
        
        prediction = self.model.predict(instance_array)[0]
        prediction_proba = self.model.predict_proba(instance_array)[0]
        
        # SHAP explanation
        if self.shap_explainer is None:
            self.initialize_shap()
        
        shap_vals = self.shap_explainer.shap_values(instance_array)
        
        # Get top contributing features
        shap_contributions = list(zip(
            self.feature_names,
            shap_vals[0] if isinstance(shap_vals, list) else shap_vals.flatten()
        ))
        shap_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # LIME explanation
        lime_exp = self.explain_instance_lime(instance)
        
        explanation = {
            'prediction': int(prediction),
            'probability': {
                'no_sepsis': float(prediction_proba[0]),
                'sepsis': float(prediction_proba[1])
            },
            'top_shap_contributors': [
                {'feature': feat, 'contribution': float(val)}
                for feat, val in shap_contributions[:10]
            ],
            'lime_explanation': lime_exp.as_list()[:10]
        }
        
        return explanation
    
    def save_explanations(self, explanations, filepath):
        """
        Save explanations to file
        
        Args:
            explanations: Dictionary of explanations
            filepath: Path to save file
        """
        import json
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(explanations, f, indent=2)
        
        logger.info(f"Explanations saved to {filepath}")
