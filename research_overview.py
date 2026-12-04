import streamlit as st
from html import escape


def _dark_table(headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    st.markdown(
        f'<div class="ro-table-wrap"><table class="ro-dark-table"><thead><tr>{head}</tr></thead>'
        f'<tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True
    )


def _card(title, body, accent="cyan"):
    st.markdown(
        f'<div class="ro-card ro-{accent}"><div class="ro-card-title">{title}</div>'
        f'<div class="ro-card-body">{body}</div></div>',
        unsafe_allow_html=True
    )

def render_research_overview():
    st.html("""
        <div class="hero-label">MATRIQ RESEARCH PLATFORM · STUDY FOUNDATION</div>
        <h1 class="hero-title">Research Overview</h1>
        <div class="hero-description">The research rationale, questions, users, evidence base,
        data strategy, and methodological framework behind MATRIQ.</div>
        <div class="ro-title-panel">
          <div class="ro-eyebrow">MASTER'S RESEARCH PROJECT</div>
          <div class="ro-main-title">MATRIQ Research Framework</div>
          <div class="ro-subtitle">Mathematics Trajectory Intelligence &amp; Quantification</div>
        </div>
        """)

    summary = [
        ("01", "RESEARCH FOCUS", "Mathematics", "cyan"),
        ("02", "CORE APPROACH", "ML + XAI", "violet"),
        ("03", "PRIMARY USER", "Teachers", "blue"),
        ("04", "ORIENTATION", "Decision Support", "green"),
    ]
    summary_cols = st.columns(4, gap="medium")
    for col, (number, label, value, accent) in zip(summary_cols, summary):
        with col:
            st.markdown(
                f'<div class="ro-summary-card ro-summary-{accent}">'
                f'<div class="ro-summary-top"><span>{number}</span><i></i></div>'
                f'<div class="ro-summary-label">{label}</div>'
                f'<div class="ro-summary-value">{value}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown(
        """
        <div class="ro-principle">
          <div class="ro-principle-kicker">THE CENTRAL RESEARCH PRINCIPLE</div>
          <div class="ro-principle-statement">Machine Learning should complement teachers' professional judgment, not replace it.</div>
          <div class="ro-principle-note">MATRIQ aims to transform educational data into transparent,
          interpretable evidence that teachers can evaluate alongside classroom knowledge and observations.</div>
        </div>
        """, unsafe_allow_html=True
    )

    tabs = st.tabs(["01 · Rationale", "02 · Questions & Objectives", "03 · Users & Literature",
                    "04 · Data & Contribution", "05 · Methodology"])

    with tabs[0]:
        st.markdown(
            '<div class="ro-section-intro"><span>01 / THE CASE FOR MATRIQ</span>'
            '<h2>Rationale</h2><p>Why earlier, explainable insight matters in mathematics education.</p></div>',
            unsafe_allow_html=True
        )

        st.markdown("## Background and urgency")
        st.markdown(
            "Mathematics develops logical reasoning, analytical thinking, and problem-solving skills. "
            "Yet students may experience difficulties for different reasons and may require different forms "
            "of academic support. Recognising those needs early is an important educational challenge."
        )

        st.markdown(
            """
            <div class="ro-insight-banner">
              <div class="ro-insight-icon">✦</div>
              <div><div class="ro-insight-kicker">THE INFORMATION CHALLENGE</div>
              <div class="ro-insight-title">A student's learning story is spread across many signals.</div>
              <div class="ro-insight-copy">Diagnostic assessments, quizzes, homework, chapter tests, examinations,
              classroom participation, and attendance each reveal only part of the picture. Considered together,
              these indicators may reveal patterns that are difficult to synthesise consistently across many students.</div></div>
            </div>
            """, unsafe_allow_html=True
        )

        st.markdown("## Two connected challenges")
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown(
                '<div class="ro-challenge-card ro-challenge-cyan"><div class="ro-card-index">CHALLENGE 01</div>'
                '<div class="ro-challenge-title">Educational</div><p>Students with similar overall results may experience different learning challenges. '
                'Teachers need to synthesise multiple indicators over time, not rely on a single result.</p>'
                '<div class="ro-card-foot">UNDERSTANDING THE LEARNER</div></div>', unsafe_allow_html=True
            )
        with b:
            st.markdown(
                '<div class="ro-challenge-card ro-challenge-violet"><div class="ro-card-index">CHALLENGE 02</div>'
                '<div class="ro-challenge-title">Technological</div><p>Predictive performance alone is insufficient when a model cannot explain why it flags a student. '
                'Teachers need understandable reasoning before considering model output.</p>'
                '<div class="ro-card-foot">UNDERSTANDING THE MODEL</div></div>', unsafe_allow_html=True
            )

        st.markdown("## Problem statement")
        st.markdown(
            "Secondary schools generate substantial educational data, but these data are often examined "
            "separately rather than integrated into a coherent understanding of student learning. Although "
            "machine learning can identify patterns associated with academic underachievement, models that "
            "provide predictions without adequate explanations may have limited practical value for teachers."
        )
        st.markdown(
            '<div class="ro-problem-callout"><div class="ro-problem-label">THE CENTRAL RESEARCH PROBLEM</div>'
            "<div class=\"ro-problem-text\">The central problem is not whether machine learning can replace teachers' judgment, "
            'but how explainable machine learning can organise educational data into transparent and meaningful '
            'evidence to support earlier mathematics intervention.</div></div>', unsafe_allow_html=True
        )

        st.markdown("## Why this research matters")
        reasons = [
            ("01", "Earlier attention", "Support identification of students who may benefit from additional mathematics support.", "cyan"),
            ("02", "Multiple indicators", "Examine patterns across educational indicators rather than relying on a single result.", "blue"),
            ("03", "Transparent reasoning", "Make model recommendations more understandable through Explainable AI.", "violet"),
            ("04", "Teacher-centred use", "Keep educators responsible for evaluating evidence and deciding on support.", "green"),
        ]
        cols = st.columns(2, gap="medium")
        for i, (number, title, body, accent) in enumerate(reasons):
            with cols[i % 2]:
                st.markdown(
                    f'<div class="ro-why-card ro-why-{accent}"><span>{number}</span>'
                    f'<div><h4>{title}</h4><p>{body}</p></div></div>', unsafe_allow_html=True
                )

    with tabs[1]:
        st.markdown(
            '<div class="ro-section-intro"><span>02 / WHAT THE STUDY SEEKS TO ANSWER</span>'
            '<h2>Questions &amp; Objectives</h2><p>Four research questions paired with four corresponding objectives.</p></div>',
            unsafe_allow_html=True
        )
        st.markdown("## Research questions")
        st.caption("The questions below preserve the wording and intent of the research proposal.")
        questions = [
            "How can an explainable machine learning framework be developed to support the early identification of mathematics underachievement among secondary school students?",
            "Which educational indicators contribute most significantly to identifying students who may require early mathematics intervention?",
            "How can Explainable Artificial Intelligence improve teachers' understanding and interpretation of machine learning recommendations?",
            "To what extent can an explainable machine learning framework support teachers in making earlier and more informed intervention decisions?"
        ]
        objectives = [
            "Develop an explainable machine learning framework that supports the early identification of mathematics underachievement among secondary school students.",
            "Investigate which educational indicators contribute most significantly to identifying students who may require early mathematics intervention.",
            "Apply Explainable Artificial Intelligence techniques to make machine learning recommendations transparent and interpretable for teachers.",
            "Evaluate the proposed framework as a decision-support tool that complements teachers' professional judgment in mathematics education."
        ]
        q_col, o_col = st.columns(2, gap="large")
        with q_col:
            st.markdown('<div class="ro-column-heading ro-q-heading">RESEARCH QUESTIONS <span>RQ / 01–04</span></div>', unsafe_allow_html=True)
            for i, q in enumerate(questions, 1):
                st.markdown(
                    f'<div class="ro-qa-card ro-q-card"><div class="ro-qa-top"><span>RQ 0{i}</span><i>QUESTION</i></div>'
                    f'<div class="ro-qa-text">{q}</div></div>', unsafe_allow_html=True
                )
        with o_col:
            st.markdown('<div class="ro-column-heading ro-o-heading">RESEARCH OBJECTIVES <span>OBJ / 01–04</span></div>', unsafe_allow_html=True)
            for i, objective in enumerate(objectives, 1):
                st.markdown(
                    f'<div class="ro-qa-card ro-o-card"><div class="ro-qa-top"><span>OBJ 0{i}</span><i>OBJECTIVE</i></div>'
                    f'<div class="ro-qa-text">{objective}</div></div>', unsafe_allow_html=True
                )

        st.markdown("## Expected outcomes")
        st.caption("These describe intended outputs of the research, not completed findings.")
        outcomes = [
            "An explainable machine learning framework for supporting the early identification of mathematics underachievement.",
            "Greater understanding of how educational variables contribute to students' mathematics learning.",
            "A demonstration of how Explainable Artificial Intelligence can be integrated into educational decision-support systems."
        ]
        out_cols = st.columns(3, gap="medium")
        for i, outcome in enumerate(outcomes, 1):
            with out_cols[i-1]:
                st.markdown(
                    f'<div class="ro-outcome-card"><div class="ro-outcome-no">0{i}</div>'
                    f'<div class="ro-outcome-text">{outcome}</div></div>', unsafe_allow_html=True
                )
        st.markdown(
            '<div class="ro-caution"><strong>Research integrity note</strong> — Model performance, feature contributions, '
            'teacher understanding, and intervention value must be evaluated through the research process. '
            'They should not be presented as established findings before evaluation.</div>', unsafe_allow_html=True
        )

    with tabs[2]:
        st.markdown("## Intended users and their needs")
        st.write("The proposal positions teachers as the primary users because they interpret student learning evidence and make instructional decisions.")
        users = [
            {"User": "Mathematics teachers", "Role": "Primary users",
             "Needs": "Identify students who may need support; understand indicators behind model outputs; review explanations alongside classroom observations; retain control over intervention decisions."},
            {"User": "School leaders / academic coordinators", "Role": "Potential secondary users",
             "Needs": "Review aggregated patterns and consider how decision-support evidence may inform academic support planning. This is a proposed extension, not a validated user requirement."},
            {"User": "Researchers and educational data practitioners", "Role": "Research / technical users",
             "Needs": "Inspect data, reproduce preprocessing, compare models, evaluate performance, and examine explanations and limitations."}
        ]
        _dark_table(
            ["User", "Role", "Needs"],
            [[item["User"], item["Role"], item["Needs"]] for item in users]
        )

        st.markdown("## Literature review: thematic foundation")
        st.write(
            "The literature relevant to MATRIQ can be organised into four connected themes. "
            "The references below form a starting evidence base; they must be read and critically "
            "synthesised in the final paper."
        )
        for title, body in [
            ("01 · Educational Data Mining and Learning Analytics",
             "Computational methods for analysing educational data, understanding learning processes, and informing educational practice."),
            ("02 · Student performance prediction",
             "Classification and regression for predicting student outcomes. Context, target construction, feature timing, and validation determine what a model can legitimately claim."),
            ("03 · Explainable Artificial Intelligence",
             "Interpretable models and post-hoc methods such as LIME and SHAP can help explain model behaviour; explanations should be assessed for faithfulness and stability."),
            ("04 · Human-centred and responsible educational AI",
             "Educational decision support must consider fairness, privacy, contextual interpretation, and educators' role. Predictive associations are not causal explanations.")
        ]:
            _card(title, body, "cyan")

        st.markdown("### Selected scientific references")
        references = [
            ("Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance. 5th FUture Business Technology Conference.", "https://www3.dsi.uminho.pt/pcortez/student.pdf"),
            ("Romero, C., & Ventura, S. (2010). Educational data mining: A review of the state of the art. IEEE Transactions on Systems, Man, and Cybernetics, Part C, 40(6), 601–618.", "https://doi.org/10.1109/TSMCC.2010.2053532"),
            ("Baker, R. S. J. d., & Inventado, P. S. (2014). Educational data mining and learning analytics. In Learning Analytics: From Research to Practice.", "https://doi.org/10.1007/978-1-4614-3305-7_4"),
            ("Peña-Ayala, A. (2014). Educational data mining: A survey and a data mining-based analysis of recent works. Expert Systems with Applications, 41(4), 1432–1462.", "https://doi.org/10.1016/j.eswa.2013.08.042"),
            ("Bakhshinategh, B., Zaiane, O. R., ElAtia, S., & Ipperciel, D. (2018). Educational data mining applications and tasks: A survey of the last 10 years. Education and Information Technologies, 23, 537–553.", "https://doi.org/10.1007/s10639-017-9616-z"),
            ("Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. WIREs Data Mining and Knowledge Discovery, 10, e1355.", "https://doi.org/10.1002/widm.1355"),
            ("Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). 'Why should I trust you?': Explaining the predictions of any classifier. Proceedings of KDD 2016.", "https://doi.org/10.1145/2939672.2939778"),
            ("Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.", "https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html"),
            ("Ersozlu, Z., Taheri, S., & Koch, I. (2024). A review of machine learning methods used for educational data. Education and Information Technologies, 29, 22125–22145.", "https://doi.org/10.1007/s10639-024-12704-0"),
            ("Gunasekara, S., & Saarela, M. (2025). Systematic literature review on explainable learning analytics and educational data mining. IEEE Access, 13, 214387–214408.", "https://doi.org/10.1109/ACCESS.2025.3643645"),
            ("Choi, W.-C., Lam, C.-T., Pang, P. C.-I., & Mendes, A. J. (2025). A systematic literature review of explainable AI for interpreting student performance prediction in computer science and STEM education. ITiCSE 2025.", "https://doi.org/10.1145/3724363.3729027"),
            ("Qiang, M., Liu, Z., & Zhang, R. (2026). Explainable AI in education: Integrating educational domain knowledge into the deep learning model for improved student performance prediction. Scientific Reports, 16, 9515.", "https://doi.org/10.1038/s41598-026-40538-y")
        ]
        for i, (citation, url) in enumerate(references, 1):
            st.markdown(
                f'<div class="ro-reference"><span class="ro-ref-index">{i:02d}</span>'
                f'<span>{citation}<br><a href="{url}" target="_blank">Open publication ↗</a></span></div>',
                unsafe_allow_html=True
            )
        st.caption(
            "Curated starting set based on publisher, conference, and repository records. "
            "Verify full bibliographic details, read each source, and connect them explicitly "
            "to the final research argument before submission."
        )

    with tabs[3]:
        st.markdown("## Research context and experimental data")
        st.markdown(
            """
            <div class="ro-context-grid">
              <div class="ro-context-card">
                <div class="ro-eyebrow">PROPOSAL CONTEXT</div>
                <div class="ro-context-title">International secondary school</div>
                <p>The proposal describes an intended educational context in which teachers work with students with different learning abilities, habits, and academic backgrounds.</p>
                <span class="ro-context-tag">Intended context</span>
              </div>
              <div class="ro-context-card">
                <div class="ro-eyebrow">CURRENT TAS EXPERIMENTS</div>
                <div class="ro-context-title">UCI Student Performance · Mathematics</div>
                <p>Current experimental work uses the public Mathematics subject file (student-mat.csv), not confidential records from the intended school context.</p>
                <span class="ro-context-tag">Public experimental dataset</span>
              </div>
            </div>
            """, unsafe_allow_html=True
        )
        st.markdown("### Dataset characteristics")
        _dark_table(
            ["Characteristic", "Description"],
            [
                ("Dataset", "UCI Student Performance"),
                ("Selected file", "student-mat.csv — Mathematics"),
                ("Observations", "395 students"),
                ("Attributes", "33 variables"),
                ("Grade scale", "0–20"),
                ("Target source", "G3 — final mathematics grade"),
                ("Operational threshold", "G3 < 10 for provisional underachievement class"),
                ("Missing values", "0 reported in selected CSV"),
                ("Source population", "Two Portuguese secondary schools"),
            ]
        )

        st.markdown("### Experimental scenarios")
        a, b = st.columns(2)
        with a:
            _card("Scenario A · Primary classification",
                  "Target: binary label from G3 (<10 versus ≥10). Predictors: non-grade variables only. "
                  "G1 and G2 are excluded to avoid grade-based leakage and examine an early-identification-oriented setup.", "cyan")
        with b:
            _card("Scenario B · Secondary regression",
                  "Target: continuous G3. Predictors: selected non-grade variables plus G1 and G2. "
                  "This is a later performance-trajectory prediction setting, not the same early-identification task.", "violet")

        st.markdown("### Legal use and data governance")
        st.write(
            "The UCI repository identifies the dataset as available under the Creative Commons Attribution "
            "4.0 International (CC BY 4.0) licence. The repository requests citation of the dataset and its "
            "original study. The current experiments use the public research dataset; no confidential school "
            "records are represented here."
        )
        st.markdown(
            "- Dataset repository: [UCI Machine Learning Repository — Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)\n"
            "- Dataset DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T)\n"
            "- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
        )

        st.markdown("### Dataset limitations")
        for item in [
            "The dataset represents two Portuguese secondary schools; findings cannot automatically be generalised to other countries, curricula, age groups, or school systems.",
            "The data are observational. Predictive associations do not establish that a variable causes mathematics underachievement.",
            "The Mathematics file has 395 records, a relatively small sample for complex model development and subgroup analysis.",
            "The timing of every questionnaire variable is not fully documented, so the dataset cannot by itself validate a real-time early-warning deployment.",
            "The 38 records with G3 = 0 are retained in the primary target audit, with a sensitivity analysis planned; the circumstances behind those zero grades remain unclear.",
            "The observed coding of failures requires documentation because the CSV values and accompanying data dictionary description are not fully aligned."
        ]:
            st.markdown(f"- {item}")

        st.markdown("## Intended research contribution")
        for title, body in [
            ("Framework contribution", "A connected workflow combining educational data, machine learning, and explainability for mathematics underachievement research."),
            ("Analytical contribution", "An empirical investigation of educational indicators associated with the operational target, including broad and educationally focused feature comparisons."),
            ("Explainability contribution", "Global and individual-level explanations intended to make model behaviour more understandable to educators."),
            ("Practical contribution", "A teacher-centred decision-support prototype presenting model evidence for professional review rather than automated student labelling.")
        ]:
            _card(title, body, "blue")
        st.markdown(
            '<div class="ro-data-note"><strong>DATA CONTEXT &amp; VALIDATION</strong>'
            '<p>The public UCI experiments provide an initial empirical test of the framework. They do not '
            "constitute validation in the proposal's intended school context. Local validation would require "
            'appropriate access, permissions, data governance, and a separate evaluation.</p></div>',
            unsafe_allow_html=True
        )

    with tabs[4]:
        st.markdown("## End-to-end methodology")
        st.write(
            "The methodology connects the educational problem, dataset properties, mathematical foundations, "
            "model experiments, explainability, and application implementation into one research workflow."
        )
        stages = [
            ("01", "Problem formulation", "Define the educational problem, research questions, intended users, and decision-support requirements."),
            ("02", "Literature and data review", "Review EDM, learning analytics, performance prediction, XAI, dataset documentation, licence, and limitations."),
            ("03", "Data understanding and EDA", "Inspect dimensions, types, distributions, missing values, outliers, relationships, and target construction."),
            ("04", "Preprocessing and feature design", "Build leakage-aware pipelines, encode variables, define A1/A2/B feature sets, and split data appropriately."),
            ("05", "Mathematical and ML experiments", "Explain and implement selected supervised and unsupervised methods; compare reproducible experiments."),
            ("06", "Evaluation and optimization", "Use suitable metrics, cross-validation, tuning, regularization, error analysis, ablation, robustness, and computational comparisons."),
            ("07", "Explainability analysis", "Examine global and local feature contributions and assess whether explanations are meaningful and contextually appropriate."),
            ("08", "Application implementation", "Integrate validated models and explanations into an interactive Streamlit decision-support prototype."),
            ("09", "Scientific accountability", "Document code, experiments, interpretation, limitations, AI use, reproducibility, and individual learning evidence.")
        ]
        for number, title, description in stages:
            st.markdown(
                f'<div class="ro-method-step"><div class="ro-method-number">{number}</div>'
                f'<div><div class="ro-method-title">{title}</div>'
                f'<div class="ro-method-description">{description}</div></div></div>',
                unsafe_allow_html=True
            )

        st.markdown("## Experimental design at a glance")
        a, b = st.columns(2)
        with a:
            _card("Scenario A · Classification",
                  "A1: broad non-grade feature set. A2: educationally focused feature set. "
                  "Target from G3 using threshold 10. G1 and G2 excluded from predictors.", "cyan")
        with b:
            _card("Scenario B · Regression",
                  "Predict continuous G3 using selected non-grade indicators and earlier grades G1 and G2. "
                  "This is a later prediction setting.", "violet")

        st.markdown("## Evaluation principles")
        c1, c2, c3 = st.columns(3)
        with c1:
            _card("Classification", "Accuracy, precision, recall, F1-score, ROC-AUC / PR-AUC, and confusion matrix.", "blue")
        with c2:
            _card("Regression", "MAE, MSE, RMSE, R², residual analysis, and actual-versus-predicted plots.", "blue")
        with c3:
            _card("Model quality", "Cross-validation, error analysis, robustness, subgroup checks, and computational cost.", "blue")

        st.markdown("## Alignment with the TAS")
        tas = [
            ("Soal 1", "Research formulation, users, literature, data, contribution, methodology."),
            ("Soal 2", "EDA, descriptive statistics, missing values, outliers, correlation, preprocessing, feature engineering and selection."),
            ("Soal 3", "Mathematical foundations and independent implementation of core algorithm components."),
            ("Soal 4", "Comparative supervised-learning experiments for classification and regression."),
            ("Soal 5", "Unsupervised learning, clustering, PCA, and feature-selection comparisons."),
            ("Soal 6", "Validation, tuning, regularization, bias-variance, ablation, robustness, and error analysis."),
            ("Soal 7", "Interactive Streamlit application, model integration, prediction, interpretation, and basic MLOps."),
            ("Soal 8", "Written scientific accountability, reproducible code, modification evidence, AI-use disclosure, and reflection.")
        ]
        _dark_table(["TAS component", "MATRIQ evidence"], tas)
        st.markdown(
            '<div class="ro-method-note"><strong>RESEARCH STATUS</strong>'
            '<p>This is a planned research workflow. Experimental results, best-performing models, feature rankings, '
            'and teacher-usefulness claims will only be added after the corresponding analyses are completed.</p></div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="ro-footer-note">MATRIQ IS A RESEARCH DECISION-SUPPORT PROTOTYPE. '
        'Model outputs are evidence for review, not definitive judgments about students '
        'or substitutes for teacher expertise.</div>',
        unsafe_allow_html=True
    )
