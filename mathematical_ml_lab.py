"""MATRIQ Mathematical Foundations & ML Lab.

Interactive theory and model demonstrations. Regression/classification benchmarks
use reproducible synthetic data and are educational demonstrations, not research findings.
"""
from __future__ import annotations

import html
import os

import numpy as np
import pandas as pd
import streamlit as st
from dataset_manager import get_active_dataset
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              GradientBoostingRegressor, GradientBoostingClassifier)
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.naive_bayes import GaussianNB

try:
    from xgboost import XGBRegressor, XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


# -----------------------------------------------------------------------------
# Shared presentation helpers
# -----------------------------------------------------------------------------
def _header():
    st.html("""
    <div class="hero-label">MATRIQ RESEARCH PLATFORM · THEORY TO COMPUTATION</div>
    <h1 class="hero-title">Mathematical Foundations &amp; ML Lab</h1>
    <div class="hero-description">Explore the mathematics, compare the complete regression and classification algorithm set, and connect model behaviour with educational research.</div>
    """)
    st.markdown("""
    <div class="matriq-notice"><span class="notice-indicator"></span>
    <span><b>LAB STATUS · ALGORITHM LEARNING & COMPARISON</b><br>
    Benchmark results use reproducible synthetic data. They demonstrate algorithm behaviour and are not findings from the UCI Student Performance dataset.</span></div>
    """, unsafe_allow_html=True)


def _section_title(kicker, title, description):
    st.markdown(f"<div class='section-eyebrow'>{kicker}</div>", unsafe_allow_html=True)
    st.subheader(title)
    st.caption(description)


def _render_ml_callout(message: str, kind: str = "info"):
    """Render a MATRIQ notice instead of Streamlit's pale native alert panel."""
    safe_message = html.escape(str(message))
    variant = kind if kind in {"info", "warning", "success"} else "info"
    st.markdown(
        f"<div class='ml-callout ml-callout-{variant}' role='note'>"
        f"<span class='ml-callout-mark' aria-hidden='true'></span>"
        f"<div class='ml-callout-text'>{safe_message}</div></div>",
        unsafe_allow_html=True,
    )


def _dark_plot(fig, ax=None):
    fig.patch.set_alpha(0)
    axes = [ax] if ax is not None else fig.axes
    for axis in axes:
        axis.set_facecolor((0, 0, 0, 0))
        axis.tick_params(colors="#9CB2CC")
        axis.xaxis.label.set_color("#9CB2CC")
        axis.yaxis.label.set_color("#9CB2CC")
        axis.title.set_color("#EAF4FF")
        for spine in axis.spines.values():
            spine.set_color((0.45, 0.58, 0.72, 0.25))
        axis.grid(alpha=0.14, color="#8AA4C2")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _sigmoid(z):
    z = np.clip(z, -40, 40)
    return 1.0 / (1.0 + np.exp(-z))


def _render_ml_table(data, *, hide_index=True):
    """Render MATRIQ tables with inline dark styling.

    Inline cell styles are intentional: they prevent Streamlit or browser
    table defaults from reintroducing white table cells. Only this ML Lab
    renderer is affected; the other locked modules are untouched.
    """
    from html import escape

    frame = data.copy()
    wrapper_style = (
        "width:100%;overflow-x:auto;margin:.65rem 0 1rem;"
        "border:1px solid rgba(75,169,205,.42);border-radius:13px;"
        "background:#0b1930;box-shadow:0 8px 24px rgba(0,0,0,.16);"
    )
    table_style = (
        "width:100%;border-collapse:collapse;border-spacing:0;"
        "color:#dceaf8;background:#0b1930;font-size:.94rem;"
    )
    header_style = (
        "padding:.78rem .9rem;text-align:left;font-weight:750;"
        "color:#8fe8f4;background:#14344e;"
        "border-bottom:1px solid rgba(75,169,205,.38);white-space:nowrap;"
    )
    cell_base = (
        "padding:.72rem .9rem;color:#dceaf8;"
        "border-bottom:1px solid rgba(112,145,180,.20);"
        "text-align:left;background:#0b1930;"
    )
    html_parts = [
        f'<div class="ml-dark-table-wrap" style="{wrapper_style}">',
        f'<table class="ml-dark-table" style="{table_style}"><thead><tr>',
    ]
    if not hide_index:
        html_parts.append(f'<th style="{header_style}"> </th>')
    for column in frame.columns:
        html_parts.append(f'<th style="{header_style}">{escape(str(column))}</th>')
    html_parts.append("</tr></thead><tbody>")

    for row_number, (index_value, row) in enumerate(frame.iterrows()):
        row_background = "#142a44" if row_number % 2 else "#0b1930"
        html_parts.append("<tr>")
        if not hide_index:
            index_style = cell_base + f"background:{row_background};font-weight:650;color:#eef5ff;"
            html_parts.append(f'<th style="{index_style}">{escape(str(index_value))}</th>')
        for value in row.tolist():
            cell_style = cell_base + f"background:{row_background};"
            html_parts.append(f'<td style="{cell_style}">{escape(str(value))}</td>')
        html_parts.append("</tr>")

    html_parts.append("</tbody></table></div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 01 · Mathematical foundations
# -----------------------------------------------------------------------------
def _foundations():
    _section_title("01 · MATHEMATICAL FOUNDATIONS", "The mathematics behind learning", "Build the conceptual foundation before interpreting a model's output.")
    cards = st.columns(3)
    items = [
        ("Linear algebra", "Represent observations, features, weights, and transformations using vectors and matrices."),
        ("Calculus", "Understand derivatives and gradients as measures of how an objective changes."),
        ("Probability & statistics", "Describe uncertainty, distributions, likelihood, and patterns in observed data."),
    ]
    for col, (title, body) in zip(cards, items):
        with col:
            st.markdown(f"<div class='ml-concept-card'><div class='ml-card-kicker'>CORE CONCEPT</div><h3>{title}</h3><p>{body}</p></div>", unsafe_allow_html=True)
    st.markdown("### From an educational record to a mathematical representation")
    st.write("A dataset can be represented as a matrix **X**, where each row represents an observation and each column represents a measured feature. A target vector **y** contains the outcome that a supervised model is trained to estimate.")
    st.latex(r"X \in \mathbb{R}^{n\times p},\qquad y\in\mathbb{R}^{n}")
    st.write("For MATRIQ, a row may represent one student and columns may represent recorded educational indicators. Feature eligibility depends on the prediction scenario and the time at which an intervention is intended.")
    with st.expander("Explore a simple feature matrix"):
        _render_ml_table(pd.DataFrame([[2, 1, 4], [3, 0, 2], [1, 2, 5]], index=["Student A", "Student B", "Student C"], columns=["Study time", "Past failures", "Absences"]), hide_index=False)
        st.caption("Illustrative values only — not student records from the research dataset.")
    st.markdown("### A model learns by minimizing an objective")
    st.latex(r"\theta^*=\arg\min_{\theta} J(\theta)")
    st.write("Different algorithms define different model structures, loss functions, regularization terms, and optimization procedures. The model is therefore more than a software command.")
    with st.expander("Key mathematical ideas used across the algorithm catalogue"):
        st.markdown("**Distance:** \\(d(x_i,x_j)=\\sqrt{\\sum_k(x_{ik}-x_{jk})^2}\\) — central to nearest-neighbour methods and many clustering methods.\n\n**Regularization:** \\(J(\\beta)=L(\\beta)+\\lambda\\Omega(\\beta)\\) — penalizes model complexity.\n\n**Ensemble averaging:** \\(\\hat f(x)=\\frac{1}{B}\\sum_{b=1}^{B}f_b(x)\\) — combines multiple learners.\n\n**Gradient update:** \\(\\theta_{t+1}=\\theta_t-\\alpha\\nabla J(\\theta_t)\\) — updates parameters in the direction that reduces the objective.")


# -----------------------------------------------------------------------------
# Algorithm catalogue metadata and model factories
# -----------------------------------------------------------------------------
REGRESSION_INFO = {
    "Linear Regression": ("Fits a linear relationship between predictors and a continuous outcome.", r"\hat y=\beta_0+\sum_{j=1}^{p}\beta_jx_j", "Simple, interpretable baseline; sensitive to outliers and nonlinear patterns."),
    "Decision Tree Regression": ("Partitions feature space into regions and predicts a value in each terminal leaf.", r"\hat y(x)=\frac{1}{|R_m|}\sum_{i\in R_m}y_i", "Captures nonlinear relationships; a deep tree can overfit and be unstable."),
    "Random Forest Regression": ("Averages predictions from many trees trained on bootstrap samples and random feature subsets.", r"\hat f(x)=\frac{1}{B}\sum_{b=1}^{B}T_b(x)", "Often robust and flexible; less directly interpretable than one tree."),
    "Support Vector Regression (SVR)": ("Fits a function while tolerating errors inside an epsilon-insensitive tube.", r"L_\epsilon(y,f(x))=\max(0,|y-f(x)|-\epsilon)", "Can model nonlinear patterns with kernels; scaling and hyperparameters matter."),
    "k-Nearest Neighbors Regression": ("Predicts from the average target values of the k closest training observations.", r"\hat y(x)=\frac{1}{k}\sum_{i\in N_k(x)}y_i", "Intuitive and local; sensitive to scaling, distance choice, and dimensionality."),
    "Gradient Boosting Regression": ("Builds an additive sequence of trees, each correcting errors from the current ensemble.", r"F_m(x)=F_{m-1}(x)+\eta h_m(x)", "Models complex patterns; learning rate and tree depth require tuning."),
    "XGBoost Regression": ("An optimized gradient-boosted tree implementation with regularization and efficient training.", r"\mathcal{L}=\sum_i l(y_i,\hat y_i)+\sum_k\Omega(f_k)", "Powerful for structured data; tuning and careful validation are important."),
    "Ridge Regression": ("Linear regression with an L2 penalty that shrinks coefficients.", r"J(\beta)=\sum_i(y_i-\hat y_i)^2+\lambda\sum_j\beta_j^2", "Useful with correlated predictors; generally does not set coefficients exactly to zero."),
    "Lasso Regression": ("Linear regression with an L1 penalty that can shrink some coefficients to zero.", r"J(\beta)=\sum_i(y_i-\hat y_i)^2+\lambda\sum_j|\beta_j|", "Can perform coefficient-based feature selection; selection can be unstable with correlated features."),
}
CLASSIFICATION_INFO = {
    "Logistic Regression": ("Models class probability through the logistic (sigmoid) function.", r"P(y=1|x)=\sigma(\beta_0+\beta^Tx)", "Interpretable probabilistic baseline; linear decision boundary unless features are transformed."),
    "Decision Tree Classification": ("Splits observations using feature rules to create increasingly homogeneous leaves.", r"Gini=1-\sum_{k=1}^{K}p_k^2", "Easy to explain; deep trees can overfit."),
    "Random Forest Classification": ("Combines votes from many decorrelated decision trees.", r"\hat y=\operatorname{mode}\{T_1(x),...,T_B(x)\}", "Flexible and robust; model-level explanations are less simple than a single tree."),
    "Support Vector Machine (SVM)": ("Finds a decision boundary with a large margin; kernels allow nonlinear boundaries.", r"\min_{w,b}\frac12||w||^2+C\sum_i\xi_i", "Effective in many feature spaces; scaling and C/kernel settings matter."),
    "k-Nearest Neighbors Classification": ("Assigns the most common class among the k nearest observations.", r"\hat y=\operatorname{mode}\{y_i:i\in N_k(x)\}", "Simple local method; sensitive to scaling, k, and class imbalance."),
    "Naive Bayes": ("Applies Bayes' theorem with a conditional-independence assumption between features.", r"P(y|x)\propto P(y)\prod_jP(x_j|y)", "Fast probabilistic baseline; independence assumption may be unrealistic."),
    "Gradient Boosting Classification": ("Adds weak learners sequentially to improve classification loss.", r"F_m(x)=F_{m-1}(x)+\eta h_m(x)", "Captures nonlinear patterns; can overfit without regularization and validation."),
    "XGBoost Classification": ("Uses regularized gradient-boosted trees for classification.", r"\mathcal{L}=\sum_i l(y_i,\hat y_i)+\sum_k\Omega(f_k)", "Strong structured-data method; tuning and calibration may be needed."),
}


def _regression_models(seed, complexity, trees, neighbors, alpha, l1_ratio):
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regression": DecisionTreeRegressor(max_depth=complexity, min_samples_leaf=2, random_state=seed),
        "Random Forest Regression": RandomForestRegressor(n_estimators=trees, max_depth=None if complexity == 0 else complexity, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "Support Vector Regression (SVR)": make_pipeline(StandardScaler(), SVR(C=2.0, epsilon=0.15, kernel="rbf")),
        "k-Nearest Neighbors Regression": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=neighbors, weights="distance")),
        "Gradient Boosting Regression": GradientBoostingRegressor(n_estimators=trees, max_depth=min(complexity or 3, 5), learning_rate=0.05, random_state=seed),
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
        "Lasso Regression": make_pipeline(StandardScaler(), Lasso(alpha=max(alpha * 0.08, 0.001), max_iter=10000)),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost Regression"] = XGBRegressor(n_estimators=trees, max_depth=max(2, complexity or 3), learning_rate=0.05, objective="reg:squarederror", subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, random_state=seed, n_jobs=2, verbosity=0)
    return models


def _classification_models(seed, complexity, trees, neighbors, alpha):
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=seed)),
        "Decision Tree Classification": DecisionTreeClassifier(max_depth=complexity, min_samples_leaf=2, random_state=seed),
        "Random Forest Classification": RandomForestClassifier(n_estimators=trees, max_depth=None if complexity == 0 else complexity, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1),
        "Support Vector Machine (SVM)": make_pipeline(StandardScaler(), SVC(C=1.5, kernel="rbf", probability=True, class_weight="balanced", random_state=seed)),
        "k-Nearest Neighbors Classification": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=neighbors, weights="distance")),
        "Naive Bayes": GaussianNB(var_smoothing=alpha * 1e-9),
        "Gradient Boosting Classification": GradientBoostingClassifier(n_estimators=trees, max_depth=min(complexity or 3, 5), learning_rate=0.05, random_state=seed),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost Classification"] = XGBClassifier(n_estimators=trees, max_depth=max(2, complexity or 3), learning_rate=0.05, objective="binary:logistic", eval_metric="logloss", subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, random_state=seed, n_jobs=2, verbosity=0)
    return models


def _feature_data(task, seed, noise, separation, imbalance):
    if task == "regression":
        X, y = make_regression(n_samples=520, n_features=8, n_informative=6, noise=noise, effective_rank=None, random_state=seed)
    else:
        weights = [imbalance, 1 - imbalance]
        X, y = make_classification(n_samples=600, n_features=8, n_informative=5, n_redundant=1, n_clusters_per_class=2, class_sep=separation, weights=weights, flip_y=0.025, random_state=seed)
    names = ["Study time", "Absences", "Past failures", "Family support", "School support", "Activities", "Travel time", "Health indicator"]
    return pd.DataFrame(X, columns=names), np.asarray(y)


def _run_regression_lab():
    _section_title("02 · REGRESSION ALGORITHM LAB", "Compare all regression algorithms", "Train and compare the eight entries in your regression list. Ridge and Lasso are shown separately because they use different penalties.")
    names = list(REGRESSION_INFO.keys())
    selected = st.selectbox("Inspect an algorithm", names, key="reg_algorithm_detail")
    desc, equation, caution = REGRESSION_INFO[selected]
    st.markdown(f"<div class='ml-algorithm-card'><div class='ml-card-kicker'>REGRESSION · ALGORITHM PROFILE</div><h3>{selected}</h3><p>{desc}</p></div>", unsafe_allow_html=True)
    st.latex(equation)
    st.caption(f"Interpretation and limitation: {caution}")
    with st.expander("What should I understand about this method?"):
        st.markdown(f"**Main idea:** {desc}\n\n**Potential value:** Consider whether the method's assumptions and flexibility suit the data structure.\n\n**Caution:** {caution}\n\n**MATRIQ connection:** In Scenario B, the continuous target is final mathematics grade G3. G1 and G2 may be included as prior-grade predictors in that later prediction setting; this is not the same as early identification.")
    st.markdown("### Benchmark laboratory")
    c1, c2, c3 = st.columns(3)
    with c1: noise = st.slider("Data noise", 5, 60, 20, 5, key="reg_noise_all")
    with c2: test_size = st.slider("Test proportion", 0.15, 0.40, 0.25, 0.05, key="reg_test_all")
    with c3: seed = st.number_input("Random seed", 1, 999, 42, key="reg_seed_all")
    c4, c5, c6 = st.columns(3)
    with c4: depth = st.slider("Tree depth (0 = unlimited)", 0, 12, 4, key="reg_depth_all")
    with c5: trees = st.slider("Number of trees", 50, 300, 120, 25, key="reg_trees_all")
    with c6: neighbors = st.slider("k neighbours", 3, 25, 7, 2, key="reg_neighbors_all")
    alpha = st.slider("Regularization strength (Ridge/Lasso control)", 0.1, 10.0, 1.0, 0.1, key="reg_alpha_all")
    if st.button("Run regression comparison", type="primary", key="run_regression_models"):
        X, y = _feature_data("regression", int(seed), noise, 1.0, 0.5)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=int(seed))
        models = _regression_models(int(seed), depth, trees, neighbors, alpha, 0.5)
        results, predictions = [], {}
        progress = st.progress(0)
        for i, (name, model) in enumerate(models.items(), 1):
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            predictions[name] = pred
            results.append({"Algorithm": name, "MAE": mean_absolute_error(yte, pred), "RMSE": mean_squared_error(yte, pred) ** 0.5, "R²": r2_score(yte, pred)})
            progress.progress(i / len(models))
        st.session_state["matriq_reg_results"] = pd.DataFrame(results).sort_values("RMSE")
        st.session_state["matriq_reg_predictions"] = predictions
        st.session_state["matriq_reg_actual"] = yte
        st.session_state["matriq_reg_best"] = st.session_state["matriq_reg_results"].iloc[0]["Algorithm"]
    if "matriq_reg_results" in st.session_state:
        result = st.session_state["matriq_reg_results"]
        _render_ml_table(result.round(3), hide_index=True)
        best = st.session_state["matriq_reg_best"]
        _render_ml_callout(f"Lowest RMSE in this synthetic test split: {best}. This is not evidence that it will be best on the UCI dataset.", "success")
        choice = st.selectbox("View actual vs predicted values", result["Algorithm"].tolist(), key="reg_prediction_view")
        actual = st.session_state["matriq_reg_actual"]
        pred = st.session_state["matriq_reg_predictions"][choice]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.scatter(actual, pred, alpha=0.7, color="#22D3EE", s=28)
        lo, hi = min(actual.min(), pred.min()), max(actual.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#F59E0B", linewidth=2)
        ax.set(xlabel="Actual synthetic target", ylabel="Predicted target", title=f"Actual vs predicted · {choice}")
        _dark_plot(fig, ax)
    if not XGBOOST_AVAILABLE:
        _render_ml_callout("XGBoost is an optional dependency and is currently unavailable, so it is skipped in this benchmark. To enable it, run: python -m pip install xgboost in the same environment that runs Streamlit, then restart the app.", "warning")
    st.caption("All benchmark data are synthetic. Metrics are for method-learning only and must not be reported as MATRIQ research results.")


def _run_classification_lab():
    _section_title("03 · CLASSIFICATION ALGORITHM LAB", "Compare all classification algorithms", "Train and compare the eight classification entries in your list using a reproducible synthetic binary dataset.")
    names = list(CLASSIFICATION_INFO.keys())
    selected = st.selectbox("Inspect an algorithm", names, key="clf_algorithm_detail")
    desc, equation, caution = CLASSIFICATION_INFO[selected]
    st.markdown(f"<div class='ml-algorithm-card'><div class='ml-card-kicker'>CLASSIFICATION · ALGORITHM PROFILE</div><h3>{selected}</h3><p>{desc}</p></div>", unsafe_allow_html=True)
    st.latex(equation)
    st.caption(f"Interpretation and limitation: {caution}")
    with st.expander("What should I understand about this method?"):
        st.markdown(f"**Main idea:** {desc}\n\n**Potential value:** Compare the model's assumptions, decision boundary, and sensitivity to the feature scale.\n\n**Caution:** {caution}\n\n**MATRIQ connection:** Scenario A is a classification task, but its target threshold and G3 = 0 records remain under investigation. Do not treat the provisional G3 < 10 label as final.")
    st.markdown("### Benchmark laboratory")
    c1, c2, c3 = st.columns(3)
    with c1: separation = st.slider("Class separation", 0.5, 2.5, 1.2, 0.1, key="clf_sep_all")
    with c2: test_size = st.slider("Test proportion", 0.15, 0.40, 0.25, 0.05, key="clf_test_all")
    with c3: seed = st.number_input("Random seed", 1, 999, 42, key="clf_seed_all")
    c4, c5, c6 = st.columns(3)
    with c4: imbalance = st.slider("Majority-class proportion", 0.50, 0.85, 0.65, 0.05, key="clf_imbalance_all")
    with c5: depth = st.slider("Tree depth (0 = unlimited)", 0, 12, 4, key="clf_depth_all")
    with c6: trees = st.slider("Number of trees", 50, 300, 120, 25, key="clf_trees_all")
    neighbors = st.slider("k neighbours", 3, 25, 7, 2, key="clf_neighbors_all")
    alpha = st.slider("Naive Bayes smoothing control", 0.1, 10.0, 1.0, 0.1, key="clf_alpha_all")
    if st.button("Run classification comparison", type="primary", key="run_classification_models"):
        X, y = _feature_data("classification", int(seed), 1.0, separation, imbalance)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=int(seed), stratify=y)
        models = _classification_models(int(seed), depth, trees, neighbors, alpha)
        results, predictions = [], {}
        progress = st.progress(0)
        for i, (name, model) in enumerate(models.items(), 1):
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            predictions[name] = pred
            try:
                score = model.predict_proba(Xte)[:, 1]
                auc = roc_auc_score(yte, score)
            except Exception:
                auc = np.nan
            results.append({"Algorithm": name, "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred, zero_division=0), "Recall": recall_score(yte, pred, zero_division=0), "F1": f1_score(yte, pred, zero_division=0), "ROC-AUC": auc})
            progress.progress(i / len(models))
        st.session_state["matriq_clf_results"] = pd.DataFrame(results).sort_values("F1", ascending=False)
        st.session_state["matriq_clf_predictions"] = predictions
        st.session_state["matriq_clf_actual"] = yte
        st.session_state["matriq_clf_best"] = st.session_state["matriq_clf_results"].iloc[0]["Algorithm"]
    if "matriq_clf_results" in st.session_state:
        result = st.session_state["matriq_clf_results"]
        _render_ml_table(result.round(3), hide_index=True)
        _render_ml_callout(f"Highest F1 in this synthetic test split: {st.session_state['matriq_clf_best']}. This is not evidence that it will be best on the UCI dataset.", "success")
        choice = st.selectbox("View confusion matrix", result["Algorithm"].tolist(), key="clf_matrix_view")
        cm = confusion_matrix(st.session_state["matriq_clf_actual"], st.session_state["matriq_clf_predictions"][choice])
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        im = ax.imshow(cm, cmap="winter")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Class 0", "Class 1"], yticklabels=["Class 0", "Class 1"], xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix · {choice}")
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center", color="#FFFFFF", fontweight="bold")
        _dark_plot(fig, ax)
    if not XGBOOST_AVAILABLE:
        _render_ml_callout("XGBoost is an optional dependency and is currently unavailable, so it is skipped in this benchmark. To enable it, run: python -m pip install xgboost in the same environment that runs Streamlit, then restart the app.", "warning")
    st.caption("All benchmark data are synthetic. For an imbalanced educational target, accuracy alone is insufficient; inspect precision, recall, F1, ROC-AUC, and the confusion matrix.")


# -----------------------------------------------------------------------------
# 04 · Algorithm mathematics & gradient descent
# -----------------------------------------------------------------------------
def _algorithm_lab():
    _section_title("04 · ALGORITHM MATHEMATICS", "See how core functions behave", "Adjust parameters and observe transformations used by several algorithms.")
    mode = st.radio("Choose a function", ["Sigmoid", "Linear function"], horizontal=True, key="ml_function_mode")
    if mode == "Sigmoid":
        slope = st.slider("Slope / weight", 0.2, 5.0, 1.5, 0.1, key="sig_slope")
        bias = st.slider("Bias", -5.0, 5.0, 0.0, 0.1, key="sig_bias")
        x = np.linspace(-6, 6, 300); y = _sigmoid(slope * x + bias)
        fig, ax = plt.subplots(figsize=(8, 3.5)); ax.plot(x, y, linewidth=3, color="#22D3EE")
        ax.axhline(0.5, linestyle="--", linewidth=1, color="#A78BFA", alpha=0.8)
        ax.set(xlabel="Input z", ylabel="Output σ(z)", ylim=(-0.04, 1.04), title="Sigmoid transformation")
        _dark_plot(fig, ax); st.latex(r"\sigma(z)=\frac{1}{1+e^{-z}},\qquad z=wx+b")
        _render_ml_callout("The sigmoid maps real-valued inputs to (0, 1). Logistic regression uses it to represent an estimated class probability.", "info")
    else:
        weight = st.slider("Weight (slope)", -3.0, 3.0, 1.2, 0.1, key="lin_weight")
        bias = st.slider("Bias (intercept)", -5.0, 5.0, 0.5, 0.1, key="lin_bias")
        x = np.linspace(-5, 5, 200); y = weight * x + bias
        fig, ax = plt.subplots(figsize=(8, 3.5)); ax.plot(x, y, linewidth=3, color="#22D3EE")
        ax.set(xlabel="Input x", ylabel="Output ŷ", title="Linear transformation")
        _dark_plot(fig, ax); st.latex(r"\hat y=wx+b")
        _render_ml_callout("The weight controls the slope; the bias shifts the line vertically. Linear models combine inputs through weighted sums.", "info")


def _math_to_code():
    _section_title("05 · MATHEMATICS TO CODE", "Gradient descent, one update at a time", "Follow the optimization steps for a simple one-parameter linear model.")
    learning_rate = st.slider("Learning rate (α)", 0.001, 0.20, 0.05, 0.001, key="gd_lr")
    steps = st.slider("Number of update steps", 1, 100, 25, key="gd_steps")
    initial_w = st.slider("Initial weight", -2.0, 3.0, -1.0, 0.1, key="gd_initial")
    x = np.array([0., 1., 2., 3., 4.]); y = np.array([1.1, 2.9, 5.2, 6.8, 9.1])
    w, b = float(initial_w), 0.0; history = []; n = len(x)
    for step in range(steps + 1):
        pred = w * x + b; loss = float(np.mean((pred - y) ** 2)); history.append((step, w, b, loss))
        if step == steps: break
        error = pred - y; dw = (2 / n) * np.sum(error * x); db = (2 / n) * np.sum(error)
        w -= learning_rate * dw; b -= learning_rate * db
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("**Objective function**"); st.latex(r"J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(wx_i+b-y_i)^2")
        st.markdown("**Parameter updates**"); st.latex(r"w\leftarrow w-\alpha\frac{\partial J}{\partial w}\quad ;\quad b\leftarrow b-\alpha\frac{\partial J}{\partial b}")
        st.metric("Final mean squared error", f"{history[-1][3]:.4f}"); st.metric("Final weight", f"{history[-1][1]:.4f}"); st.metric("Final bias", f"{history[-1][2]:.4f}")
    with right:
        hist = pd.DataFrame(history, columns=["Step", "Weight", "Bias", "MSE"]); fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(hist["Step"], hist["MSE"], color="#22D3EE", linewidth=2.5); ax.set(xlabel="Update step", ylabel="Mean squared error", title="Optimization trace"); _dark_plot(fig, ax)
    with st.expander("Inspect the parameter-update table"):
        _render_ml_table(hist.round(5), hide_index=True)
    st.caption("Illustrative five-point dataset. Learning rate and initialization affect the optimization path and convergence behaviour.")


# -----------------------------------------------------------------------------
# 06 · Unsupervised learning & research connection
# -----------------------------------------------------------------------------
def _unsupervised_lab():
    _section_title(
        "06 · UNSUPERVISED LEARNING",
        "Explore structure without predefined labels",
        "Compare clustering and dimensionality-reduction methods. Begin with synthetic data, then explore eligible non-grade indicators in the Mathematics dataset.",
    )
    source = st.radio("Data source", ["Synthetic learning data", "UCI Mathematics dataset"], horizontal=True, key="unsup_source")
    if source == "Synthetic learning data":
        n = st.slider("Number of illustrative observations", 90, 450, 240, 30, key="unsup_n")
        spread = st.slider("Cluster overlap / noise", 0.3, 2.0, 0.8, 0.1, key="unsup_spread")
        rng = np.random.default_rng(31)
        centers = np.array([[-2, -1, 0], [2, -1, 1], [0, 2, -1]], dtype=float)
        per = n // 3
        Xraw = np.vstack([rng.normal(loc=c, scale=spread, size=(per, 3)) for c in centers])
        feature_names = ["Illustrative feature 1", "Illustrative feature 2", "Illustrative feature 3"]
        data_note = "Synthetic observations are created only to demonstrate algorithm behaviour. They do not represent real students."
    else:
        df, active_label = get_active_dataset()
        # Exclude all grade outcomes to keep this exploratory analysis separate from grade prediction.
        # Preserve the UCI early-identification rule. Do not assume that
        # similarly named fields in user uploads have the same meaning.
        is_uci = active_label == "UCI Student Performance · Mathematics"
        excluded = [c for c in ["G1", "G2", "G3"] if c in df.columns] if is_uci else []
        eligible = df.drop(columns=excluded)
        if eligible.empty or len(eligible.columns) == 0:
            _render_ml_callout("The selected dataset has no eligible feature columns after excluding grade outcomes.", "warning")
            return
        Xframe = pd.get_dummies(eligible, drop_first=False, dtype=float)
        Xframe = Xframe.replace([np.inf, -np.inf], np.nan).fillna(Xframe.median(numeric_only=True)).fillna(0)
        Xraw = Xframe.to_numpy(dtype=float)
        feature_names = list(Xframe.columns)
        data_note = (f"{active_label}. G1, G2, and G3 are excluded from UCI feature inputs." if is_uci else f"{active_label}. All uploaded columns are currently included as candidate clustering inputs; review whether any fields should be excluded before interpreting results.") + " Clusters are exploratory and are not validated student categories."
        st.caption(f"Loaded {len(df)} records and {len(feature_names)} encoded features from {active_label}. Grade columns excluded: {', '.join(excluded) if excluded else 'none detected'}.")
    Xscaled = StandardScaler().fit_transform(Xraw)
    if len(Xscaled) < 4:
        _render_ml_callout("At least four observations are required for this demonstration.", "warning")
        return
    method = st.selectbox("Unsupervised method", ["K-Means", "Hierarchical Clustering", "DBSCAN", "Principal Component Analysis (PCA)"], key="unsup_method")
    k = st.slider("Number of clusters", 2, 8, 3, key="unsup_k")
    labels = None
    if method == "K-Means":
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(Xscaled)
        st.latex(r"\min_{C_1,\ldots,C_K}\sum_{k=1}^{K}\sum_{x_i\in C_k}\|x_i-\mu_k\|^2")
        st.caption(f"K-Means assigns each observation to the nearest centroid and updates centroids to reduce within-cluster sum of squares. Inertia: {model.inertia_:.2f}.")
    elif method == "Hierarchical Clustering":
        linkage = st.selectbox("Linkage criterion", ["ward", "complete", "average", "single"], key="hier_linkage")
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        labels = model.fit_predict(Xscaled)
        st.latex(r"d(A,B)=\min_{a\in A,b\in B}\|a-b\|\quad\text{(single-link example)}")
        st.caption("Agglomerative clustering starts with individual observations and repeatedly merges groups. The linkage criterion determines how distance between groups is calculated. Ward linkage is available only with Euclidean distance.")
    elif method == "DBSCAN":
        eps = st.slider("Neighbourhood radius (epsilon)", 0.2, 3.0, 0.8, 0.1, key="dbscan_eps")
        min_samples = st.slider("Minimum points", 2, 15, 5, key="dbscan_min_samples")
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Xscaled)
        st.latex(r"N_{\varepsilon}(x_i)=\{x_j:d(x_i,x_j)\leq\varepsilon\}")
        st.caption("DBSCAN forms clusters from dense neighbourhoods. Label −1 denotes observations treated as noise; DBSCAN does not require the number of clusters in advance.")
    else:
        pca = PCA(n_components=2)
        projected = pca.fit_transform(Xscaled)
        labels = None
        st.latex(r"Z=XW,\qquad \max_W\;\mathrm{Var}(XW)")
        st.caption(f"PCA creates two orthogonal components that capture {pca.explained_variance_ratio_.sum()*100:.1f}% of the variance in the scaled features.")
    if method != "Principal Component Analysis (PCA)":
        projected = PCA(n_components=2).fit_transform(Xscaled)
        n_clusters = len(set(labels) - {-1})
        noise_count = int(np.sum(labels == -1))
        if n_clusters >= 2 and n_clusters < len(labels):
            score = silhouette_score(Xscaled, labels)
            st.metric("Silhouette score", f"{score:.3f}")
        else:
            st.metric("Silhouette score", "Not defined")
        st.metric("Clusters detected", n_clusters)
        if method == "DBSCAN": st.metric("Noise observations", noise_count)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    if labels is None:
        ax.scatter(projected[:, 0], projected[:, 1], s=25, color="#22D3EE", alpha=0.8)
        ax.set_title("PCA projection · first two principal components")
    else:
        unique = sorted(np.unique(labels))
        palette = ["#22D3EE", "#A78BFA", "#F59E0B", "#34D399", "#F472B6", "#60A5FA", "#FB7185", "#C084FC", "#94A3B8"]
        for idx, lab in enumerate(unique):
            name = "Noise (−1)" if lab == -1 else f"Cluster {lab + 1}"
            ax.scatter(projected[labels == lab, 0], projected[labels == lab, 1], s=25, color=("#94A3B8" if lab == -1 else palette[idx % len(palette)]), label=name, alpha=0.82)
        ax.legend(frameon=False, labelcolor="#B8C9DD", ncol=3)
        ax.set_title(f"{method} · observations projected to 2D with PCA")
    ax.set(xlabel="Principal component 1", ylabel="Principal component 2")
    _dark_plot(fig, ax)
    if labels is not None:
        unique = sorted(np.unique(labels))
        rows = []
        for lab in unique:
            rows.append({"Group": "Noise (−1)" if lab == -1 else f"Cluster {lab + 1}", "Observations": int(np.sum(labels == lab))})
        _render_ml_table(pd.DataFrame(rows), hide_index=True)
    _render_ml_callout(data_note, "info")
    _render_ml_callout("Clusters are mathematical groupings, not naturally occurring student types or diagnoses. PCA axes are combinations of input features, not direct educational measures. Validate any educational interpretation and review it with teachers.", "warning")
    with st.expander("How should I interpret these results?"):
        st.markdown("- **K-Means:** compare cluster sizes and inertia; the selected K is a modelling choice, not a discovered truth.\n- **Hierarchical clustering:** compare how linkage changes the grouping structure.\n- **DBSCAN:** inspect the balance between detected clusters and noise points; epsilon and minimum-points settings strongly affect results.\n- **PCA:** use the explained-variance proportion to understand how much information is represented in two dimensions.\n\nFor the UCI dataset, this is exploratory analysis only. It does not establish causal relationships, student diagnoses, or intervention eligibility.")


def _learning_insights():
    _section_title("07 · LEARNING INSIGHTS", "Connect algorithm behaviour with research decisions", "Use these checkpoints to interpret models responsibly.")
    checkpoints = [("Representation", "Are observations, features, and target defined correctly?"), ("Assumptions", "What relationships or data conditions does the selected algorithm assume?"), ("Optimization", "Does the objective improve, and are settings stable?"), ("Generalization", "Does performance hold on data not used to fit the model?"), ("Interpretation", "Can the output be explained in terms meaningful to the research question?"), ("Educational use", "Does the evidence support teacher review without replacing professional judgment?")]
    for idx, (title, question) in enumerate(checkpoints, 1):
        st.markdown(f"<div class='ml-insight-row'><span class='ml-insight-number'>{idx:02d}</span><div><b>{title}</b><p>{question}</p></div></div>", unsafe_allow_html=True)
    st.markdown("### Connection to MATRIQ's experimental scenarios")
    a, b = st.columns(2)
    with a: st.markdown("<div class='ml-scenario-card'><div class='ml-card-kicker'>SCENARIO A · EARLY IDENTIFICATION</div><h3>Classification</h3><p>Use eligible non-grade indicators to estimate a provisional underachievement class. G1, G2, and G3 must not be predictors in this scenario; G3 is reserved for target construction after its grading convention is checked.</p></div>", unsafe_allow_html=True)
    with b: st.markdown("<div class='ml-scenario-card'><div class='ml-card-kicker'>SCENARIO B · PERFORMANCE TRAJECTORY</div><h3>Regression</h3><p>Estimate continuous G3 using non-grade indicators and prior grades G1 and G2. This represents a later prediction setting, not the same early-identification task.</p></div>", unsafe_allow_html=True)
    _render_ml_callout("The threshold and interpretation of G3 = 0 remain under investigation. Do not treat the provisional class as a finalized educational label.", "warning")


def render_mathematical_ml_lab():
    """Public page entry point used by app.py routing."""
    _header()
    tabs = st.tabs(["01 · Foundations", "02 · Regression", "03 · Classification", "04 · Algorithm mathematics", "05 · Mathematics to code", "06 · Unsupervised", "07 · Learning insights"])
    renderers = [_foundations, _run_regression_lab, _run_classification_lab, _algorithm_lab, _math_to_code, _unsupervised_lab, _learning_insights]
    for tab, renderer in zip(tabs, renderers):
        with tab:
            renderer()
