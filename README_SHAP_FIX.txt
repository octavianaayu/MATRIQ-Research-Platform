MATRIQ — Explainable Risk Prediction SHAP Fix

Installation:
1. Stop the Streamlit app.
2. Extract this ZIP.
3. Replace the existing explainable_risk_prediction.py with the included file.
4. Keep app.py unchanged. The uploaded app.py already imports
   render_explainable_risk_prediction and routes the existing tab correctly.
5. Restart MATRIQ.

Fixes:
- SHAP now receives numeric transformed features from the fitted preprocessing
  pipeline, rather than raw categorical strings.
- Sparse preprocessing output is supported.
- One-hot encoded SHAP contributions are grouped back to their original predictors.
- Global importance and individual contributions are calculated from the selected
  model's class-probability output.
- The local model selector now defaults to a non-baseline classifier and resets
  its previous selection. The majority-class baseline remains available as a
  benchmark and displays a caution if selected.

The data, target, threshold, predictor configuration, sidebar, and other modules
are not changed. SHAP describes the fitted model; it does not establish causation.
A locally trained model remains exploratory, not a completed evaluation experiment.
