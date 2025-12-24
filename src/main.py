"""
Main Pipeline Script
Orchestrates the complete sepsis detection and explainability pipeline
"""

import sys
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path(__file__).parent))

from data_preprocessing import SepsisDataPreprocessor
from model import SepsisClassifier
from explainability import ModelExplainer
from visualization import SepsisVisualizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main execution pipeline"""
    
    logger.info("=" * 60)
    logger.info("SEPSIS DETECTION WITH EXPLAINABLE AI")
    logger.info("=" * 60)
    
    # Configuration
    DATA_PATH = 'data/patients.csv'
    MODEL_PATH = 'outputs/models/sepsis_model.pkl'
    
    # Step 1: Data Preprocessing
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: DATA PREPROCESSING")
    logger.info("=" * 60)
    
    preprocessor = SepsisDataPreprocessor(DATA_PATH, test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test, feature_names = preprocessor.prepare_data()
    
    # Step 2: Model Training
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: MODEL TRAINING")
    logger.info("=" * 60)
    
    classifier = SepsisClassifier(random_state=42)
    classifier.train(X_train, y_train)
    
    # Step 3: Model Evaluation
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: MODEL EVALUATION")
    logger.info("=" * 60)
    
    metrics = classifier.evaluate(X_test, y_test)
    
    # Save model
    classifier.save_model(MODEL_PATH)
    
    # Step 4: Explainability Analysis
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: EXPLAINABILITY ANALYSIS")
    logger.info("=" * 60)
    
    explainer = ModelExplainer(
        model=classifier.model,
        X_train=X_train,
        feature_names=feature_names
    )
    
    # Compute SHAP values (using a sample for efficiency)
    shap_values, X_explain = explainer.compute_shap_values(X_test, sample_size=500)
    shap_stats = explainer.get_shap_summary_stats()
    
    logger.info("\nTop 10 Most Important Features (SHAP):")
    for i, feature_info in enumerate(shap_stats['top_10_features'], 1):
        logger.info(f"{i}. {feature_info['feature']}: {feature_info['importance']:.4f}")
    
    # Step 5: Visualization
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: CREATING VISUALIZATIONS")
    logger.info("=" * 60)
    
    visualizer = SepsisVisualizer(output_dir='outputs/figures')
    
    # Get predictions for visualization
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)[:, 1]
    
    # Performance plots
    visualizer.plot_confusion_matrix(y_test, y_pred)
    visualizer.plot_roc_curve(y_test, y_pred_proba)
    visualizer.plot_precision_recall_curve(y_test, y_pred_proba)
    
    # Feature importance
    feature_importance = classifier.get_feature_importance()
    visualizer.plot_feature_importance(feature_importance, top_n=20)
    
    # SHAP visualizations
    visualizer.plot_shap_summary(shap_values, X_explain)
    visualizer.plot_shap_bar(shap_values, X_explain)
    
    # Individual prediction explanation
    sample_idx = 0
    sample_instance = X_test.iloc[sample_idx]
    
    logger.info(f"\nExplaining prediction for sample {sample_idx}...")
    individual_explanation = explainer.explain_prediction(sample_instance, sample_idx)
    
    logger.info(f"Prediction: {'SEPSIS' if individual_explanation['prediction'] == 1 else 'NO SEPSIS'}")
    logger.info(f"Sepsis Probability: {individual_explanation['probability']['sepsis']:.4f}")
    logger.info("\nTop 5 Contributing Features (SHAP):")
    for i, contrib in enumerate(individual_explanation['top_shap_contributors'][:5], 1):
        logger.info(f"{i}. {contrib['feature']}: {contrib['contribution']:.4f}")
    
    # LIME explanation for the same instance
    lime_exp = explainer.explain_instance_lime(sample_instance, num_features=10)
    visualizer.plot_lime_explanation(lime_exp, 
                                    save_name=f'lime_explanation_sample_{sample_idx}.png')
    
    # Model report
    visualizer.create_model_report(metrics)
    
    # Save explanations
    explainer.save_explanations(
        {
            'shap_stats': shap_stats,
            'sample_explanation': individual_explanation
        },
        'outputs/explanations/model_explanations.json'
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=" * 60)
    logger.info(f"\nOutputs saved to:")
    logger.info(f"  - Model: {MODEL_PATH}")
    logger.info(f"  - Figures: outputs/figures/")
    logger.info(f"  - Explanations: outputs/explanations/")
    logger.info("\n" + "=" * 60)


if __name__ == "__main__":
    main()
