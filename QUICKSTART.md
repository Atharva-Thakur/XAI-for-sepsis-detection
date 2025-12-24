# Quick Start Guide

## Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify installation
python -c "import xgboost, shap, lime; print('All dependencies installed!')"
```

## Running the Pipeline

```bash
# Run the complete pipeline
python src/main.py
```

**Expected Runtime**: 10-30 minutes depending on your hardware and dataset size.

## What Gets Created

After running, you'll have:

1. **Trained Model** (`outputs/models/sepsis_model.pkl`)
   - Ready to use for predictions
   - Can be loaded with `joblib.load()`

2. **Visualizations** (`outputs/figures/`)
   - `confusion_matrix.png` - Prediction accuracy
   - `roc_curve.png` - ROC curve
   - `precision_recall_curve.png` - PR curve (important for imbalanced data)
   - `feature_importance.png` - Which features matter most
   - `shap_summary.png` - SHAP feature impacts
   - `shap_bar.png` - Mean SHAP importance
   - `lime_explanation_*.png` - Individual prediction explanations
   - `model_report.txt` - Detailed metrics

3. **Explanations** (`outputs/explanations/`)
   - `model_explanations.json` - Detailed SHAP statistics

## Making Predictions

```bash
# Run example prediction
python examples/predict_example.py
```

## Understanding the Output

### Model Performance
- **ROC-AUC > 0.85**: Good discrimination
- **PR-AUC > 0.70**: Good for imbalanced data
- **Recall (Sensitivity)**: % of sepsis cases caught
- **Precision**: % of sepsis predictions that are correct

### SHAP Explanations
- Red features: Push prediction toward SEPSIS
- Blue features: Push prediction away from SEPSIS
- Position on x-axis: Strength of effect

### Feature Importance
Top features typically include:
- Lactate levels (elevated in sepsis)
- WBC (White Blood Cell count)
- Temperature
- Heart Rate variability
- Blood pressure metrics

## Troubleshooting

### Out of Memory
If you get memory errors:
```python
# In src/main.py, reduce sample_size in line:
shap_values, X_explain = explainer.compute_shap_values(X_test, sample_size=200)
```

### Dataset Not Found
Ensure `DATA/patients.csv` exists in the project root.

### Installation Issues
```bash
# Try upgrading pip first
pip install --upgrade pip

# Install packages one by one if needed
pip install pandas numpy scikit-learn
pip install xgboost
pip install shap lime
pip install matplotlib seaborn
```

## Customization

### Change Test Size
In `src/main.py`:
```python
preprocessor = SepsisDataPreprocessor(DATA_PATH, test_size=0.3)  # 30% for testing
```

### Adjust Model Parameters
In `src/model.py`, modify XGBoost parameters:
```python
self.model = xgb.XGBClassifier(
    n_estimators=300,  # More trees
    max_depth=8,       # Deeper trees
    learning_rate=0.05 # Slower learning
)
```

### Change Visualizations
In `src/main.py`, modify or add visualization calls:
```python
visualizer.plot_feature_importance(feature_importance, top_n=30)  # Show more features
```

## Next Steps

1. **Analyze Results**: Review the generated figures and metrics
2. **Tune Model**: Adjust hyperparameters based on performance
3. **Feature Engineering**: Add more clinical features if available
4. **Validation**: Test on different patient populations
5. **Deployment**: Integrate with clinical systems (requires regulatory approval)

## Key Files

- `src/data_preprocessing.py` - Data preparation logic
- `src/model.py` - Model training and evaluation
- `src/explainability.py` - SHAP and LIME implementations
- `src/visualization.py` - All plotting functions
- `src/main.py` - Complete pipeline orchestration

## Support

For issues or questions:
1. Check the logs for error messages
2. Review the README.md for detailed documentation
3. Ensure all dependencies are properly installed
4. Verify the dataset format matches expected structure
