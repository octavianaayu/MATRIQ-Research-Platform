
import streamlit as st
from pathlib import Path
from textwrap import dedent

from components.sidebar import render_sidebar


# =========================================================
# MATRIQ — MATHEMATICS TRAJECTORY INTELLIGENCE & QUANTIFICATION
# =========================================================


# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="MATRIQ | Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# 2. PROJECT PATHS
PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR / "assets"


# 3. LOAD CUSTOM CSS
def load_css():
    css_file = ASSETS_DIR / "style.css"

    if css_file.exists():
        css_content = css_file.read_text(encoding="utf-8")

        st.markdown(
            f"<style>{css_content}</style>",
            unsafe_allow_html=True
        )


load_css()


# 4. HTML RENDERING HELPER
def render_html(content):
    """Render custom HTML using Streamlit's dedicated HTML renderer."""
    html = dedent(content).strip()
    st.html(html)


# 5. REUSABLE PAGE HEADER
def render_page_header(label, title, description):

    render_html(
        f"""
        <div class="hero-label">
            {label}
        </div>

        <h1 class="hero-title">
            {title}
        </h1>

        <div class="hero-description">
            {description}
        </div>
        """
    )


# 6. REUSABLE DEVELOPMENT NOTICE
def render_development_notice(message):

    render_html(
        f"""
        <div class="matriq-notice">
            <span class="notice-indicator"></span>
            <span>{message}</span>
        </div>
        """
    )


# =========================================================
# 7. HOME PAGE
# =========================================================

def set_home_page(page):
    """Update the shared navigation state when a Home module is selected."""
    st.session_state["matriq_navigation"] = page


def render_home():
    """Render the MATRIQ module-launcher dashboard."""

    render_html(
        """
        <section class="home-hero">
            <div class="home-hero-copy">
                <div class="hero-label">INTELLIGENT MATHEMATICS EDUCATION RESEARCH</div>
                <h1 class="home-title">Welcome to <span>MATRIQ</span></h1>
                <div class="home-subtitle">
                    Mathematics Trajectory Intelligence &amp; Quantification
                </div>
                <p class="home-description">
                    An explainable machine learning research platform for exploring
                    mathematics learning patterns, investigating potential
                    underachievement, and supporting evidence-informed educational decisions.
                </p>
                <div class="home-status">
                    <span class="status-dot"></span>
                    Research prototype · Modules are being developed progressively
                </div>
            </div>
            <div class="home-hero-art" aria-hidden="true">
                <div class="orbit orbit-one"></div>
                <div class="orbit orbit-two"></div>
                <div class="hero-core">
                    <span class="core-symbol">M</span>
                    <span class="core-caption">DATA · LEARNING · INSIGHT</span>
                </div>
                <span class="hero-node node-one">ƒ(x)</span>
                <span class="hero-node node-two">Σ</span>
                <span class="hero-node node-three">π</span>
            </div>
        </section>
        """
    )

    render_html(
        """
        <div class="module-section-heading">
            <div>
                <div class="section-eyebrow">YOUR RESEARCH WORKSPACE</div>
                <h2>Explore MATRIQ Modules</h2>
                <p>Select a module to open its research workspace.</p>
            </div>
            <div class="module-count">07 <span>MODULES</span></div>
        </div>
        """
    )

    modules = [
        {
            "page": "Research Overview",
            "number": "01",
            "icon": "◈",
            "title": "Research Overview",
            "description": "Explore the research background, objectives, questions, and methodological direction.",
            "tag": "RESEARCH FRAMEWORK",
            "accent": "cyan",
        },
        {
            "page": "Dataset Explorer & EDA",
            "number": "02",
            "icon": "▤",
            "title": "Dataset Explorer & EDA",
            "description": "Inspect educational data, understand variables, and examine distributions and data quality.",
            "tag": "DATA ANALYSIS",
            "accent": "blue",
        },
        {
            "page": "Mathematical Foundations & ML Lab",
            "number": "03",
            "icon": "∑",
            "title": "Mathematical Foundations & ML Lab",
            "description": "Connect mathematical theory with computational implementation and machine learning experiments.",
            "tag": "MODEL DEVELOPMENT",
            "accent": "violet",
        },
        {
            "page": "Student Learning Profiles",
            "number": "04",
            "icon": "◎",
            "title": "Student Learning Profiles",
            "description": "Investigate similarities, patterns, and potential learning profiles through unsupervised learning.",
            "tag": "LEARNING PATTERNS",
            "accent": "cyan",
        },
        {
            "page": "Model Evaluation & Optimization",
            "number": "05",
            "icon": "▥",
            "title": "Model Evaluation & Optimization",
            "description": "Compare predictive performance, examine errors, validate models, and explore optimization.",
            "tag": "MODEL VALIDATION",
            "accent": "violet",
        },
        {
            "page": "Explainable Risk Prediction",
            "number": "06",
            "icon": "⌘",
            "title": "Explainable Risk Prediction",
            "description": "Explore model predictions and understand the factors contributing to individual outputs.",
            "tag": "EXPLAINABLE AI",
            "accent": "blue",
        },
        {
            "page": "Research Documentation",
            "number": "07",
            "icon": "▧",
            "title": "Research Documentation",
            "description": "Access the research methodology, theoretical foundations, experimental procedures, and records.",
            "tag": "RESEARCH RECORD",
            "accent": "amber",
        },
    ]

    columns = st.columns(2, gap="large")

    for index, module in enumerate(modules):
        with columns[index % 2]:
            render_html(
                f"""
                <div class="module-card module-{module['accent']}">
                    <div class="module-card-top">
                        <span class="module-number">{module['number']}</span>
                        <span class="module-icon">{module['icon']}</span>
                    </div>
                    <div class="module-tag">{module['tag']}</div>
                    <div class="module-title">{module['title']}</div>
                    <div class="module-description">{module['description']}</div>
                </div>
                """
            )
            st.button(
                "Open module  →",
                key=f"home_open_{module['number']}",
                type="secondary",
                use_container_width=True,
                on_click=set_home_page,
                args=(module["page"],),
            )

    render_html(
        """
        <div class="home-principle">
            <div class="principle-mark">✦</div>
            <div>
                <div class="principle-heading">A research decision-support platform</div>
                <p>
                    MATRIQ is designed to complement educational judgment—not replace it.
                    Model outputs should be interpreted as analytical evidence, not
                    definitive judgments about individual students.
                </p>
            </div>
        </div>
        """
    )


# =========================================================
# 8. RESEARCH OVERVIEW
# =========================================================

def render_research_overview():

    render_page_header(
        "MATRIQ RESEARCH PLATFORM",
        "Research Overview",
        "Explore the research motivation, objectives, questions, "
        "and methodological direction behind MATRIQ."
    )

    st.markdown("## Research Background")

    st.write(
        "Mathematics learning performance is influenced by multiple "
        "educational factors. Although teachers can observe student "
        "performance through assessments and classroom activities, "
        "identifying complex patterns across multiple indicators "
        "can be challenging."
    )

    st.write(
        "MATRIQ explores how Machine Learning and Explainable AI "
        "can complement educational judgment by identifying "
        "potential mathematics underachievement and providing "
        "interpretable evidence."
    )

    st.markdown("## Research Objectives")

    objectives = [
        "Develop an explainable Machine Learning framework "
        "for identifying potential mathematics underachievement.",

        "Investigate educational indicators associated with "
        "mathematics learning performance.",

        "Evaluate and compare suitable Machine Learning algorithms.",

        "Provide interpretable model outputs to support "
        "educational decision-making."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    st.markdown("## Central Research Question")

    st.info(
        "How can explainable Machine Learning help identify "
        "secondary school students who may be at risk of "
        "mathematics underachievement while providing "
        "interpretable evidence for teachers?"
    )

    render_development_notice(
        "Research findings will be updated after the experimental "
        "analysis has been completed."
    )


# =========================================================
# 9. DATASET EXPLORER & EDA
# =========================================================

def render_dataset_explorer():

    render_page_header(
        "MATRIQ RESEARCH PLATFORM",
        "Dataset Explorer & EDA",
        "Explore educational data through descriptive statistics, "
        "data quality analysis, and visual exploration."
    )

    st.markdown("## Dataset Exploration")

    st.write(
        "This module will provide tools for understanding the "
        "structure, characteristics, and quality of the selected "
        "educational dataset."
    )

    st.markdown("### Planned Analysis")

    analysis_items = [
        "Dataset overview and variable descriptions",
        "Missing value analysis",
        "Descriptive statistics",
        "Distribution of mathematics performance",
        "Outlier detection",
        "Correlation analysis",
        "Data preprocessing and feature engineering"
    ]

    for item in analysis_items:
        st.markdown(f"- {item}")

    render_development_notice(
        "Dataset analysis components will be integrated "
        "after the research dataset has been finalized."
    )


# =========================================================
# 10. MATHEMATICAL FOUNDATIONS & ML LAB
# =========================================================

def render_ml_lab():

    render_page_header(
        "MATRIQ RESEARCH PLATFORM",
        "Mathematical Foundations & ML Lab",
        "Explore the mathematical foundations and computational "
        "implementation of Machine Learning algorithms."
    )

    st.markdown("## Learning and Experimentation")

    st.write(
        "This module connects mathematical theory with practical "
        "Python implementation and Machine Learning experiments."
    )

    st.markdown("### Planned Components")

    components = [
        "Mathematical foundations of Logistic Regression",
        "Sigmoid function and probability estimation",
        "Log-loss and gradient descent",
        "Independent NumPy implementation",
        "Comparison with scikit-learn",
        "Supervised learning experiments"
    ]

    for item in components:
        st.markdown(f"- {item}")

    render_development_notice(
        "Mathematical demonstrations and executable experiments "
        "will be integrated progressively."
    )


# =========================================================
# 11. STUDENT LEARNING PROFILES
# =========================================================

def render_learning_profiles():

    render_page_header(
        "MATRIQ RESEARCH PLATFORM",
        "Student Learning Profiles",
        "Explore patterns and potential learning profiles "
        "through unsupervised Machine Learning."
    )

    st.markdown("## Learning Profile Analysis")

    st.write(
        "This module will investigate similarities and patterns "
        "among educational observations using clustering and "
        "dimensionality reduction techniques."
    )

    st.markdown("### Planned Methods")

    methods = [
        "K-Means Clustering",
        "Hierarchical Clustering",
        "Principal Component Analysis (PCA)",
        "Feature selection",
        "Cluster evaluation using Silhouette Score",
        "Interpretation of learning profiles"
    ]

    for method in methods:
        st.markdown(f"- {method}")

    render_development_notice(
        "Learning profiles will be presented after clustering "
        "experiments and interpretation have been completed."
    )


# =========================================================
# 12. MODEL EVALUATION & OPTIMIZATION
# =========================================================

def render_model_evaluation():

    render_page_header(
        "MATRIQ RESEARCH PLATFORM",
        "Model Evaluation & Optimization",
        "Evaluate model performance, investigate errors, "
        "and examine opportunities for model improvement."
    )

    st.markdown("## Model Evaluation")

    st.write(
        "Predictive models must be evaluated using appropriate "
        "validation procedures and multiple performance metrics."
    )

    st.markdown("### Planned Evaluation Components")

    evaluation_items = [
        "Accuracy, precision, recall, and F1-score",
        "ROC-AUC and precision-recall analysis",
        "Confusion matrix",
        "Cross-validation",
        "Hyperparameter optimization",
        "Regularization",
        "Learning curves and bias-variance analysis",
        "Feature importance and error analysis",
        "Robustness and ablation experiments"
    ]

    for item in evaluation_items:
        st.markdown(f"- {item}")

    render_development_notice(
        "Evaluation results and optimization comparisons will be "
        "displayed after model development."
    )


# =========================================================
# 13. EXPLAINABLE RISK PREDICTION
# =========================================================

def render_risk_prediction():

    render_page_header(
        "MATRIQ RESEARCH PLATFORM",
        "Explainable Risk Prediction",
        "Explore predictive outputs and understand the factors "
        "contributing to individual model predictions."
    )

    st.markdown("## Explainable Machine Learning")

    st.write(
        "This module will integrate trained predictive models "
        "with Explainable AI techniques to provide interpretable "
        "information about model outputs."
    )

    st.markdown("### Planned Components")

    explainability_items = [
        "Individual prediction analysis",
        "Global feature importance",
        "SHAP-based explanations",
        "Feature contribution visualization",
        "New observation testing",
        "Interpretation of model uncertainty"
    ]

    for item in explainability_items:
        st.markdown(f"- {item}")

    st.warning(
        "Model predictions are intended as decision-support "
        "information, not as definitive judgments about students. "
        "Teachers' professional judgment remains essential."
    )

    render_development_notice(
        "Prediction functionality will be activated after a "
        "validated model has been developed."
    )


# =========================================================
# 14. RESEARCH DOCUMENTATION
# =========================================================

def render_documentation():

    render_page_header(
        "MATRIQ RESEARCH PLATFORM",
        "Research Documentation",
        "Explore the research methodology, theoretical foundations, "
        "experimental procedures, and documentation."
    )

    st.markdown("## Research Documentation")

    documentation_items = [
        "Research background and problem formulation",
        "Research questions and objectives",
        "Literature review and theoretical foundations",
        "Dataset description and data dictionary",
        "Machine Learning methodology",
        "Mathematical formulations",
        "Experimental design and evaluation",
        "Explainability methodology",
        "Research findings and discussion",
        "Ethical considerations and limitations",
        "References and reproducibility"
    ]

    for item in documentation_items:
        st.markdown(f"- {item}")

    render_development_notice(
        "Research documentation will be updated alongside "
        "the development of the experiments."
    )


# =========================================================
# 15. APPLICATION NAVIGATION
# =========================================================

selected_page = render_sidebar()


# =========================================================
# 16. PAGE ROUTING
# =========================================================

PAGE_FUNCTIONS = {
    "Home": render_home,
    "Research Overview": render_research_overview,
    "Dataset Explorer & EDA": render_dataset_explorer,
    "Mathematical Foundations & ML Lab": render_ml_lab,
    "Student Learning Profiles": render_learning_profiles,
    "Model Evaluation & Optimization": render_model_evaluation,
    "Explainable Risk Prediction": render_risk_prediction,
    "Research Documentation": render_documentation
}


# Render selected page
page_function = PAGE_FUNCTIONS.get(selected_page, render_home)
page_function()


# =========================================================
# 17. FOOTER
# =========================================================

st.markdown("")

render_html(
    """
    <div class="matriq-footer">
        <div class="footer-title">
            MATRIQ
        </div>

        <div class="footer-description">
            Mathematics Trajectory Intelligence & Quantification
        </div>

        <div class="footer-caption">
            Explainable Machine Learning for Mathematics Education Research
        </div>
    </div>
    """
)
