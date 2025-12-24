"""
Example Script: Using the trained model for predictions
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data_preprocessing import SepsisDataPreprocessor
from explainability import ModelExplainer


def predict_and_explain(model_path, patient_data):
    """
    Make a prediction and provide explanation
    
    Args:
        model_path: Path to the trained model
        patient_data: DataFrame or dict with patient features
        
    Returns:
        Prediction and explanation
    """
    # Load model
    model = joblib.load(model_path)
    
    # Make prediction
    if isinstance(patient_data, dict):
        patient_data = pd.DataFrame([patient_data])
    
    prediction = model.predict(patient_data)[0]
    probability = model.predict_proba(patient_data)[0]
    
    print(f"Prediction: {'SEPSIS RISK' if prediction == 1 else 'NO SEPSIS RISK'}")
    print(f"Probability of Sepsis: {probability[1]:.2%}")
    print(f"Probability of No Sepsis: {probability[0]:.2%}")
    
    return prediction, probability


def main():
    """Example usage"""
    
    MODEL_PATH = 'outputs/models/sepsis_model.pkl'
    
    # Check if model exists
    if not Path(MODEL_PATH).exists():
        print(f"Model not found at {MODEL_PATH}")
        print("Please run 'python src/main.py' first to train the model.")
        return
    
    # Example: Create sample patient data
    # In practice, this would come from your medical system
    sample_patient = {
        'HR_mean': 95.0,
        'HR_std': 15.2,
        'HR_min': 70.0,
        'HR_max': 120.0,
        'O2Sat_mean': 94.5,
        'O2Sat_std': 2.1,
        'O2Sat_min': 90.0,
        'Temp_mean': 38.5,
        'Temp_max': 39.2,
        'SBP_mean': 110.0,
        'SBP_std': 12.5,
        'SBP_min': 95.0,
        'MAP_mean': 75.0,
        'MAP_std': 8.3,
        'Resp_mean': 22.0,
        'Resp_max': 28.0,
        'WBC_mean': 15.2,
        'WBC_max': 18.5,
        'Lactate_mean': 2.8,
        'Lactate_max': 3.5,
        'Creatinine_mean': 1.4,
        'Creatinine_max': 1.6,
        'BUN_mean': 28.0,
        'BUN_max': 32.0,
        'Glucose_mean': 145.0,
        'Glucose_std': 25.0,
        'ICULOS_max': 24.0
    }
    
    print("Example: Predicting sepsis for a sample patient\n")
    print("Patient Features:")
    for key, value in sample_patient.items():
        print(f"  {key}: {value}")
    print()
    
    prediction, probability = predict_and_explain(MODEL_PATH, sample_patient)


if __name__ == "__main__":
    main()
