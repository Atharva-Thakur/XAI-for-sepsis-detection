"""
Visualization Module
Creates visualizations for model performance and explainability
"""

import matplotlib.pyplot as plt
import seaborn as sns
import shap
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class SepsisVisualizer:
    """Creates visualizations for sepsis detection model"""
    
    def __init__(self, output_dir='outputs/figures'):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def plot_confusion_matrix(self, y_true, y_pred, save_name='confusion_matrix.png'):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_name: Filename to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Sepsis', 'Sepsis'],
                   yticklabels=['No Sepsis', 'Sepsis'])
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Confusion matrix saved to {filepath}")
        
    def plot_roc_curve(self, y_true, y_pred_proba, save_name='roc_curve.png'):
        """
        Plot ROC curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_name: Filename to save the plot
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        from sklearn.metrics import auc
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC) Curve', 
                 fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"ROC curve saved to {filepath}")
        
    def plot_precision_recall_curve(self, y_true, y_pred_proba, 
                                    save_name='precision_recall_curve.png'):
        """
        Plot Precision-Recall curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_name: Filename to save the plot
        """
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        from sklearn.metrics import auc
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, 
                label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Precision-Recall curve saved to {filepath}")
        
    def plot_feature_importance(self, importance_dict, top_n=20, 
                               save_name='feature_importance.png'):
        """
        Plot feature importance
        
        Args:
            importance_dict: Dictionary of feature importance scores
            top_n: Number of top features to show
            save_name: Filename to save the plot
        """
        # Get top N features
        sorted_features = sorted(importance_dict.items(), 
                               key=lambda x: x[1], reverse=True)[:top_n]
        features, importance = zip(*sorted_features)
        
        plt.figure(figsize=(10, 8))
        y_pos = np.arange(len(features))
        plt.barh(y_pos, importance, color='steelblue')
        plt.yticks(y_pos, features)
        plt.xlabel('Importance Score', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance (XGBoost)', 
                 fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Feature importance plot saved to {filepath}")
        
    def plot_shap_summary(self, shap_values, X_test, save_name='shap_summary.png'):
        """
        Plot SHAP summary plot
        
        Args:
            shap_values: SHAP values
            X_test: Test data
            save_name: Filename to save the plot
        """
        plt.figure(figsize=(12, 10))
        shap.summary_plot(shap_values, X_test, show=False, max_display=20)
        plt.title('SHAP Summary Plot - Feature Impact on Model Output', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"SHAP summary plot saved to {filepath}")
        
    def plot_shap_bar(self, shap_values, X_test, save_name='shap_bar.png'):
        """
        Plot SHAP bar plot showing mean absolute impact
        
        Args:
            shap_values: SHAP values
            X_test: Test data
            save_name: Filename to save the plot
        """
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test, plot_type="bar", 
                         show=False, max_display=20)
        plt.title('SHAP Bar Plot - Mean Feature Importance', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"SHAP bar plot saved to {filepath}")
        
    def plot_shap_waterfall(self, shap_explainer, X_instance, instance_index=0,
                           save_name='shap_waterfall.png'):
        """
        Plot SHAP waterfall plot for a single prediction
        
        Args:
            shap_explainer: SHAP explainer object
            X_instance: Single instance to explain
            instance_index: Index of the instance
            save_name: Filename to save the plot
        """
        # Convert to 2D array if needed
        if len(X_instance.shape) == 1:
            X_instance = X_instance.reshape(1, -1)
        
        shap_values = shap_explainer(X_instance)
        
        plt.figure(figsize=(10, 8))
        shap.plots.waterfall(shap_values[0], show=False)
        plt.title(f'SHAP Waterfall Plot - Instance {instance_index}', 
                 fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"SHAP waterfall plot saved to {filepath}")
        
    def plot_shap_force(self, shap_explainer, X_instance, instance_index=0,
                       save_name='shap_force.png'):
        """
        Plot SHAP force plot for a single prediction
        
        Args:
            shap_explainer: SHAP explainer object
            X_instance: Single instance to explain
            instance_index: Index of the instance
            save_name: Filename to save the plot
        """
        # Convert to 2D array if needed
        if len(X_instance.shape) == 1:
            X_instance = X_instance.reshape(1, -1)
        
        shap_values = shap_explainer.shap_values(X_instance)
        expected_value = shap_explainer.expected_value
        
        # Handle XGBoost's output format
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Use positive class
            if isinstance(expected_value, list):
                expected_value = expected_value[1]
        
        plt.figure(figsize=(20, 3))
        shap.force_plot(
            expected_value,
            shap_values[0] if len(shap_values.shape) > 1 else shap_values,
            X_instance[0] if len(X_instance.shape) > 1 else X_instance,
            matplotlib=True,
            show=False
        )
        plt.title(f'SHAP Force Plot - Instance {instance_index}', 
                 fontsize=14, fontweight='bold', pad=10)
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"SHAP force plot saved to {filepath}")
        
    def plot_lime_explanation(self, lime_explanation, save_name='lime_explanation.png'):
        """
        Plot LIME explanation
        
        Args:
            lime_explanation: LIME explanation object
            save_name: Filename to save the plot
        """
        fig = lime_explanation.as_pyplot_figure()
        plt.title('LIME Feature Contribution', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filepath = self.output_dir / save_name
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"LIME explanation plot saved to {filepath}")
        
    def create_model_report(self, metrics, save_name='model_report.txt'):
        """
        Create a text report of model performance
        
        Args:
            metrics: Dictionary of evaluation metrics
            save_name: Filename to save the report
        """
        filepath = self.output_dir / save_name
        
        with open(filepath, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("SEPSIS DETECTION MODEL - PERFORMANCE REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("OVERALL METRICS:\n")
            f.write("-" * 40 + "\n")
            f.write(f"ROC-AUC Score:        {metrics['roc_auc']:.4f}\n")
            f.write(f"PR-AUC Score:         {metrics['pr_auc']:.4f}\n")
            f.write(f"Accuracy:             {metrics['accuracy']:.4f}\n")
            f.write(f"Precision (Sepsis):   {metrics['precision']:.4f}\n")
            f.write(f"Recall (Sepsis):      {metrics['recall']:.4f}\n")
            f.write(f"F1-Score (Sepsis):    {metrics['f1_score']:.4f}\n\n")
            
            f.write("CONFUSION MATRIX:\n")
            f.write("-" * 40 + "\n")
            cm = metrics['confusion_matrix']
            f.write(f"True Negatives:   {cm[0][0]}\n")
            f.write(f"False Positives:  {cm[0][1]}\n")
            f.write(f"False Negatives:  {cm[1][0]}\n")
            f.write(f"True Positives:   {cm[1][1]}\n\n")
            
            f.write("=" * 60 + "\n")
        
        logger.info(f"Model report saved to {filepath}")
