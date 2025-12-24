# Explainable AI for Sepsis Detection

A comprehensive machine learning framework for early sepsis detection with built-in explainability and interpretability features using SHAP and LIME.

## 🎯 Overview

This project implements an **Explainable AI (XAI)** system for predicting sepsis in ICU patients using time-series medical data. The framework combines powerful machine learning (XGBoost) with state-of-the-art explainability techniques to provide not just predictions, but also clear reasoning behind each decision.

## 🔍 Why Explainability Matters

In healthcare, understanding **why** a model makes a prediction is as important as the prediction itself. This project addresses this by providing:

### **Interpretability Features**

1. **SHAP (SHapley Additive exPlanations)**
   - Provides game-theory-based feature importance
   - Shows exactly how much each feature contributes to a prediction
   - Offers both global (overall model behavior) and local (individual prediction) explanations
   - Answers: *"Why did the model predict this patient has sepsis?"*

2. **LIME (Local Interpretable Model-agnostic Explanations)**
   - Creates human-understandable explanations for individual predictions
   - Shows which features pushed the prediction toward or away from sepsis
   - Works as a complementary method to SHAP for validation
   - Answers: *"What factors influenced this specific decision?"*

3. **Feature Importance Analysis**
   - Ranks clinical features by their impact on predictions
   - Helps clinicians understand which vital signs matter most
   - Validates medical knowledge against ML insights

### **Clinical Impact**

- **Trust**: Doctors can verify that the model uses clinically relevant features
- **Safety**: Identifies potential biases or spurious correlations
- **Transparency**: Makes AI decisions auditable and accountable
- **Education**: Helps medical staff understand sepsis risk factors better

## 📊 Dataset

The project uses the **patients.csv** dataset containing hourly medical measurements for ICU patients:
- **1.5+ million observations** across multiple patients
- **40+ clinical features** including vital signs, lab results, and demographics
- **Time-series data** tracking patient status hour-by-hour
- **Binary target**: SepsisLabel (0 = No Sepsis, 1 = Sepsis)

### Key Features
- Vital Signs: Heart Rate (HR), Blood Pressure (SBP, MAP, DBP), Temperature, O2 Saturation
- Laboratory Values: WBC, Lactate, Creatinine, BUN, Glucose, pH, etc.
- Demographics: Age, Gender, ICU Unit, Hospital Admission Time

## 🏗️ Architecture

### Modular Design

```
src/
├── __init__.py              # Package initialization
├── data_preprocessing.py    # Data loading, cleaning, feature engineering
├── model.py                 # XGBoost classifier with class imbalance handling
├── explainability.py        # SHAP and LIME implementations
├── visualization.py         # All plotting and reporting functions
└── main.py                  # Complete pipeline orchestration
```

### Pipeline Flow

1. **Data Preprocessing**
   - Loads hourly patient data
   - Aggregates time-series features per patient (mean, std, min, max)
   - Handles missing values with median imputation
   - Scales features for optimal model performance
   - Addresses class imbalance with stratified splitting

2. **Model Training**
   - XGBoost classifier optimized for medical data
   - Handles class imbalance with `scale_pos_weight`
   - Early stopping to prevent overfitting
   - Hyperparameters tuned for precision-recall balance

3. **Explainability Analysis**
   - **SHAP TreeExplainer**: Fast explanations for tree-based models
   - **Global explanations**: Which features matter most overall?
   - **Local explanations**: Why was this specific prediction made?
   - **LIME**: Independent validation of SHAP results

4. **Visualization & Reporting**
   - Confusion matrices and ROC curves
   - Precision-Recall curves (important for imbalanced data)
   - SHAP summary and bar plots
   - Individual prediction waterfall charts
   - LIME feature contribution plots

## 🚀 Getting Started

### Prerequisites

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Installation

```bash
# Install required packages
pip install -r requirements.txt
```

### Running the Pipeline

```bash
# Execute complete pipeline
cd /workspaces/XAI-for-sepsis-detection
python src/main.py
```

This will:
1. Load and preprocess the data
2. Train the XGBoost model
3. Evaluate performance
4. Generate SHAP and LIME explanations
5. Create comprehensive visualizations
6. Save all outputs to the `outputs/` directory

## 📈 Model Performance

The model is evaluated using multiple metrics appropriate for medical diagnosis:

- **ROC-AUC**: Overall discrimination ability
- **PR-AUC**: Performance on imbalanced data (more important for sepsis)
- **Precision**: How many predicted sepsis cases are correct?
- **Recall**: How many actual sepsis cases are caught?
- **F1-Score**: Harmonic mean of precision and recall

## 🔬 Understanding the Explanations

### SHAP Values

- **Positive SHAP value**: Feature pushes prediction toward sepsis
- **Negative SHAP value**: Feature pushes prediction away from sepsis
- **Magnitude**: Indicates strength of the effect

**Example**: A SHAP value of +0.8 for "Lactate_max" means elevated lactate strongly increases sepsis probability.

### LIME Explanations

- Shows top contributing features for each prediction
- Provides local linear approximation of model behavior
- Useful for explaining edge cases and unusual predictions

### Feature Importance

- Based on how often features are used in decision trees
- Higher importance = more critical for overall model decisions
- Helps identify which clinical measurements matter most

## 📁 Output Structure

```
outputs/
├── models/
│   └── sepsis_model.pkl              # Trained model
├── figures/
│   ├── confusion_matrix.png           # Prediction accuracy matrix
│   ├── roc_curve.png                  # ROC curve
│   ├── precision_recall_curve.png     # PR curve
│   ├── feature_importance.png         # XGBoost importance
│   ├── shap_summary.png               # SHAP feature impact
│   ├── shap_bar.png                   # Mean SHAP importance
│   ├── lime_explanation_sample_0.png  # LIME for sample prediction
│   └── model_report.txt               # Performance metrics
└── explanations/
    └── model_explanations.json        # Detailed explanations
```

## 🎓 Interpretability vs Explainability

### **Interpretability**
- How well humans can understand the model's internal logic
- XGBoost is moderately interpretable (tree-based, but complex with many trees)
- Feature importance provides some inherent interpretability

### **Explainability**
- Ability to explain specific predictions after the fact
- SHAP and LIME provide post-hoc explainability
- Translates complex model behavior into human-understandable terms

**This project provides both**: Using an interpretable base model (XGBoost) enhanced with powerful explanation tools (SHAP, LIME).

## 🛠️ Key Technologies

- **XGBoost**: Gradient boosting for high accuracy and speed
- **SHAP**: Unified approach to explaining ML model predictions
- **LIME**: Model-agnostic local explanations
- **Scikit-learn**: Data preprocessing and metrics
- **Pandas/NumPy**: Data manipulation
- **Matplotlib/Seaborn**: Visualization

## 📚 Further Reading

- [SHAP Documentation](https://shap.readthedocs.io/)
- [LIME Paper](https://arxiv.org/abs/1602.04938)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Interpretable ML Book](https://christophm.github.io/interpretable-ml-book/)

## 📄 License

See LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! This is an educational project demonstrating XAI principles in healthcare.

---

**Note**: This is a research/educational framework. Clinical deployment would require extensive validation, regulatory approval, and integration with healthcare systems.