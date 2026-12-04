MATRIQ — Mathematical Foundations & ML Lab update

This package expands the Mathematical Foundations & ML Lab to include the full algorithm list supplied by the user.

Regression catalogue:
- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Support Vector Regression (SVR)
- k-Nearest Neighbors Regression
- Gradient Boosting Regression
- XGBoost Regression
- Ridge Regression
- Lasso Regression

Classification catalogue:
- Logistic Regression
- Decision Tree Classification
- Random Forest Classification
- Support Vector Machine (SVM)
- k-Nearest Neighbors Classification
- Naive Bayes
- Gradient Boosting Classification
- XGBoost Classification

Ridge and Lasso are separately demonstrated although they appeared together as one item in the supplied regression list. XGBoost is included when the xgboost package is installed. If absent, install it using: pip install xgboost

The algorithm comparison labs use reproducible synthetic data. Their scores are educational demonstrations only, not MATRIQ research results and not results from the UCI Student Performance dataset. The provisional G3 < 10 target is not treated as finalized.

Run from the project directory:
    streamlit run app.py

Preservation note:
- app.py is unchanged, so Home and page routing are preserved.
- research_overview.py is unchanged.
- dataset_explorer.py is unchanged.
- components/sidebar.py is unchanged.
- Only mathematical_ml_lab.py, scoped additions to assets/style.css, and this README are updated.
- Keep your existing MATRIQ_logo.png in assets/.

Expanded Unsupervised Learning lab: K-Means, Agglomerative/Hierarchical Clustering, DBSCAN, and PCA. Includes synthetic learning mode and exploratory UCI Mathematics mode. G1, G2, and G3 are excluded from unsupervised feature inputs.

Optional XGBoost installation: python -m pip install xgboost

Dataset Manager update
- Added dataset_manager.py as a shared, session-scoped dataset registry.
- UCI Student Performance Mathematics remains the built-in default and is never overwritten by uploads.
- CSV, XLSX, and XLS uploads are added as separate selectable datasets.
- Dataset Explorer provides a general overview, data-quality table, and preview for uploaded datasets that do not contain G1/G2/G3.
- The active dataset selector is available in Dataset Explorer, Mathematical Foundations & ML Lab, Student Learning Profiles, Model Evaluation & Optimization, and Explainable Risk Prediction.
- The Unsupervised Learning section now reads the active dataset rather than hard-coding the UCI CSV.
- Uploaded datasets are held in Streamlit session state; they are not persisted to disk and may need to be uploaded again in a new session.
