MATRIQ — Model Evaluation & Optimization visual correction

Replace only this file in your MATRIQ project:
- model_evaluation.py

Do NOT replace app.py, assets/style.css, sidebar.py, Home, Research Overview,
Dataset Explorer & EDA, Student Learning Profiles, or any other module.

Changes in this revision:
- Applies the MATRIQ Orbitron heading style explicitly to this module title.
- Replaces white Streamlit result tables with compact dark MATRIQ-styled tables.
- Reduces the confusion-matrix footprint and applies a dark, readable chart theme.
- Places the classification report beside the confusion matrix and renders it as a
  readable dark table instead of low-contrast preformatted text.
- Applies the dark chart theme to regression diagnostics as well.

The model algorithms, data splits, metrics, optimization procedure, dataset selection,
research safeguards, and CSV export logic are not intentionally changed.

Validation performed: Python syntax compilation passed. Streamlit is not installed in
the file-generation environment, so a live app/browser rendering test could not be run.
Restart Streamlit after replacing model_evaluation.py.
