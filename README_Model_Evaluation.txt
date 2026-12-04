MATRIQ - Model Evaluation & Optimization

Replace/add these two files in your MATRIQ project root:
1. app.py (replace the existing app.py with this minimally routed version)
2. model_evaluation.py (add this new module)

No other files are changed. The existing fixed sidebar, Home, Research Overview,
Dataset Explorer & EDA, Student Learning Profiles, dataset manager, and ML Lab
are retained as-is in the source used for this update.

The new module uses the shared active dataset selected at the top of MATRIQ.
It supports classification and regression, a baseline plus multiple algorithms,
train/validation/test comparison, held-out test diagnostics, cross-validated
hyperparameter search using training data only, and CSV export.

UCI Mathematics classification derives a provisional label from G3 and excludes
G1/G2/G3 from predictors. UCI regression predicts G3 and allows G1/G2 as predictors;
this is explicitly a later-stage trajectory scenario, not early identification.
For user datasets, choose a suitable target and predictors.

Restart Streamlit after copying the files. Optional XGBoost appears only if xgboost
is installed in the same Python environment.
