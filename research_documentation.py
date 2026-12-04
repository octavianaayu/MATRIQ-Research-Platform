
"""MATRIQ Research Documentation workspace — Phase 1."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st


DATA_DIR = Path("data")
STORAGE_FILE = DATA_DIR / "research_documentation.json"

STATUS_OPTIONS = ["Planned", "In Progress", "Completed"]

SECTIONS = [
    {
        "id": "research_formulation",
        "title": "Research Formulation",
        "group": "Research Foundation",
        "purpose": "Establish the research context, problem, questions, objectives, and intended users.",
        "prompts": [
            "Research background and context",
            "Problem statement and research gap",
            "Research questions and objectives",
            "Intended users and their needs",
            "Research scope and expected contribution",
        ],
    },
    {
        "id": "literature_review",
        "title": "Literature Review",
        "group": "Research Foundation",
        "purpose": "Document relevant scientific literature and theoretical foundations.",
        "prompts": [
            "Key concepts and definitions",
            "Relevant theories and prior studies",
            "Comparison of related methods and findings",
            "Identified research gap",
            "Complete bibliographic references",
        ],
    },
    {
        "id": "dataset_documentation",
        "title": "Dataset Documentation",
        "group": "Data and Methodology",
        "purpose": "Describe data sources, variables, licensing, suitability, and limitations.",
        "prompts": [
            "Dataset source, citation, and access information",
            "Dataset size, population, and context",
            "Data dictionary and target definition",
            "License and permitted use",
            "Data quality observations and limitations",
        ],
    },
    {
        "id": "data_preparation",
        "title": "Data Preparation and Feature Design",
        "group": "Data and Methodology",
        "purpose": "Record preprocessing decisions and feature selection rationale.",
        "prompts": [
            "Data validation and quality checks",
            "Missing-value and duplicate handling",
            "Encoding, scaling, and transformations",
            "Feature selection and feature engineering",
            "Target construction and prevention of data leakage",
        ],
    },
    {
        "id": "research_methodology",
        "title": "Research Methodology",
        "group": "Data and Methodology",
        "purpose": "Explain the end-to-end research workflow and methodological decisions.",
        "prompts": [
            "Research design and workflow",
            "Train, validation, and test strategy",
            "Candidate algorithms and rationale",
            "Hyperparameter and optimization strategy",
            "Reproducibility settings and software environment",
        ],
    },
    {
        "id": "experiment_registry",
        "title": "Experiment Registry",
        "group": "Experimental Evidence",
        "purpose": "Maintain a traceable record of experiments and their outcomes.",
        "prompts": [
            "Experiment identifier and objective",
            "Dataset version and feature configuration",
            "Model and hyperparameter configuration",
            "Evaluation procedure and metrics",
            "Results, interpretation, and follow-up actions",
        ],
    },
    {
        "id": "evaluation_explainability",
        "title": "Evaluation and Explainability",
        "group": "Experimental Evidence",
        "purpose": "Document model evaluation, error analysis, and explainability procedures.",
        "prompts": [
            "Evaluation metrics and justification",
            "Cross-validation and model comparison",
            "Error analysis and robustness checks",
            "Global and local explainability methods",
            "Interpretation boundaries: association is not causation",
        ],
    },
    {
        "id": "findings_discussion",
        "title": "Findings, Discussion, and Reflection",
        "group": "Research Synthesis",
        "purpose": "Synthesize evidence and discuss its meaning, implications, and limitations.",
        "prompts": [
            "Main findings supported by experiment outputs",
            "Answers to each research question",
            "Comparison with prior literature",
            "Implications for teachers and decision support",
            "Limitations, reflection, and future work",
        ],
    },
    {
        "id": "ethics_references",
        "title": "Ethics, References, and Reporting",
        "group": "Research Synthesis",
        "purpose": "Record ethical safeguards, responsible communication, and reporting materials.",
        "prompts": [
            "Privacy, confidentiality, and data protection",
            "Fairness, bias, and responsible use",
            "Human oversight and teacher professional judgment",
            "References and dataset/software acknowledgements",
            "Reporting checklist and final deliverables",
        ],
    },
]

GROUPS = [
    "Research Foundation",
    "Data and Methodology",
    "Experimental Evidence",
    "Research Synthesis",
]


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _default_document():
    return {
        "schema_version": 1,
        "updated_at": _now(),
        "sections": {
            section["id"]: {
                "status": "Planned",
                "content": "",
                "updated_at": None,
            }
            for section in SECTIONS
        },
    }


def _normalise_document(raw):
    document = _default_document()

    if not isinstance(raw, dict):
        return document

    saved_sections = raw.get("sections", {})
    if not isinstance(saved_sections, dict):
        saved_sections = {}

    for section in SECTIONS:
        sid = section["id"]
        saved = saved_sections.get(sid, {})

        if not isinstance(saved, dict):
            saved = {}

        status = saved.get("status", "Planned")
        if status not in STATUS_OPTIONS:
            status = "Planned"

        content = saved.get("content", "")

        document["sections"][sid] = {
            "status": status,
            "content": content if isinstance(content, str) else str(content),
            "updated_at": saved.get("updated_at"),
        }

    document["updated_at"] = raw.get(
        "updated_at", document["updated_at"]
    )

    return document


def _load_document():
    try:
        if not STORAGE_FILE.exists():
            return _default_document()

        with STORAGE_FILE.open("r", encoding="utf-8") as file:
            return _normalise_document(json.load(file))

    except (OSError, json.JSONDecodeError) as exc:
        st.warning(
            "Saved documentation could not be read. "
            "A fresh in-memory document will be used. "
            f"Details: {exc}"
        )
        return _default_document()


def _save_document(document):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    document["updated_at"] = _now()

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(DATA_DIR),
            prefix=".research_documentation_",
            suffix=".tmp",
            delete=False,
        ) as file:
            json.dump(document, file, ensure_ascii=False, indent=2)
            file.write("\n")
            temp_path = Path(file.name)

        # Atomic replacement prevents partially written JSON files.
        os.replace(temp_path, STORAGE_FILE)

    except OSError:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def _get_document():
    key = "matriq_research_documentation"

    if key not in st.session_state:
        st.session_state[key] = _load_document()

    return st.session_state[key]


def _build_markdown(document):
    lines = [
        "# MATRIQ Research Documentation",
        "",
        f"Last updated: {document['updated_at']}",
        "",
        "> Research integrity: distinguish planned work, demonstrations, "
        "and actual empirical findings.",
        "",
    ]

    for group in GROUPS:
        lines.extend([f"## {group}", ""])

        for section in SECTIONS:
            if section["group"] != group:
                continue

            saved = document["sections"][section["id"]]

            lines.extend([
                f"### {section['title']}",
                "",
                f"**Status:** {saved['status']}",
                "",
                section["purpose"],
                "",
                saved["content"].strip()
                or "_No documentation entered yet._",
                "",
                "**Documentation prompts**",
                "",
            ])

            lines.extend(
                f"- {prompt}" for prompt in section["prompts"]
            )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_dashboard(document):
    counts = {status: 0 for status in STATUS_OPTIONS}

    for section in SECTIONS:
        status = document["sections"][section["id"]]["status"]
        counts[status] += 1

    total = len(SECTIONS)

    st.markdown("## Documentation Progress")

    cols = st.columns(4)
    cols[0].metric("Total Sections", total)
    cols[1].metric("Completed", counts["Completed"])
    cols[2].metric("In Progress", counts["In Progress"])
    cols[3].metric("Planned", counts["Planned"])

    progress = counts["Completed"] / total if total else 0

    st.progress(
        progress,
        text=f"{progress:.0%} completed",
    )

    rows = [
        {
            "Section": section["title"],
            "Research Area": section["group"],
            "Status": document["sections"][section["id"]]["status"],
            "Content": (
                "Added"
                if document["sections"][section["id"]]["content"].strip()
                else "Not started"
            ),
        }
        for section in SECTIONS
    ]

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
    )


def _render_section(section, document):
    saved = document["sections"][section["id"]]

    st.markdown(f"### {section['title']}")
    st.caption(section["purpose"])

    with st.expander("Writing prompts"):
        for prompt in section["prompts"]:
            st.markdown(f"- {prompt}")

    status_col, saved_col = st.columns([1, 2])

    with status_col:
        status = st.selectbox(
            "Documentation status",
            STATUS_OPTIONS,
            index=STATUS_OPTIONS.index(saved["status"]),
            key=f"rd_status_{section['id']}",
        )

    with saved_col:
        st.caption(
            f"Last saved: {saved['updated_at'] or 'Not saved yet'}"
        )

    content = st.text_area(
        "Research notes and documentation",
        value=saved["content"],
        height=220,
        key=f"rd_content_{section['id']}",
        placeholder="Write your research documentation here.",
    )

    if st.button(
        f"Save {section['title']}",
        key=f"rd_save_{section['id']}",
        type="primary",
        use_container_width=True,
    ):
        document["sections"][section["id"]] = {
            "status": status,
            "content": content,
            "updated_at": _now(),
        }

        try:
            _save_document(document)
            st.session_state[
                "matriq_research_documentation"
            ] = document

            st.success("Documentation saved successfully.")
            st.rerun()

        except OSError as exc:
            st.error(f"Unable to save documentation: {exc}")


def render_research_documentation():
    """Render the interactive MATRIQ Research Documentation page."""

    _apply_documentation_styles()

    document = _get_document()

    st.html("""
        <div class="hero-label">MATRIQ RESEARCH PLATFORM</div>
        <h1 class="hero-title">Research Documentation</h1>
        <div class="hero-description">
            A structured workspace to develop, track, and preserve
            the research rationale, methodology, experiments, and findings.
        </div>
    """)

    st.info(
        "Documentation is stored locally in "
        "`data/research_documentation.json`. "
        "Save each section after editing. The file is created "
        "automatically on the first save."
    )

    _render_dashboard(document)

    st.markdown("---")
    st.markdown("## Documentation Workspace")

    st.caption(
        "Work through the sections in order or update any section "
        "as your research develops."
    )

    for group in GROUPS:
        group_sections = [
            section for section in SECTIONS
            if section["group"] == group
        ]

        with st.expander(
            group,
            expanded=(group == "Research Foundation"),
        ):
            for index, section in enumerate(group_sections):
                _render_section(section, document)

                if index < len(group_sections) - 1:
                    st.divider()

    st.markdown("---")
    st.markdown("## Export Documentation")

    st.caption(
        "Export all nine sections, their statuses, and saved text."
    )

    export_document = _get_document()

    col_md, col_json = st.columns(2)

    with col_md:
        st.download_button(
            "Download Markdown",
            data=_build_markdown(export_document),
            file_name="MATRIQ_Research_Documentation.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with col_json:
        st.download_button(
            "Download JSON",
            data=json.dumps(
                export_document,
                ensure_ascii=False,
                indent=2,
            ),
            file_name="research_documentation.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("---")

    st.warning(
        "**Research integrity reminder:** Keep proposed procedures "
        "separate from completed experiments. Report findings only "
        "when supported by actual model outputs and documented evaluation. "
        "Hypothetical profiles must not be described as real student evidence."
    )


def _apply_documentation_styles():
    st.markdown(
        """
        <style>
        /* Text areas */
        div[data-testid="stTextArea"] textarea {
            background-color: #0D1B2E !important;
            color: #EAF2FF !important;
            border: 1px solid #334B68 !important;
            border-radius: 10px !important;
            font-size: 15px !important;
            line-height: 1.7 !important;
            caret-color: #20D5F2 !important;
        }

        div[data-testid="stTextArea"] textarea::placeholder {
            color: #8498B2 !important;
            opacity: 1 !important;
        }

        div[data-testid="stTextArea"] textarea:focus {
            border: 1px solid #16C5E5 !important;
            box-shadow: 0 0 0 1px #16C5E5 !important;
        }

        /* Status dropdown */
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #0D1B2E !important;
            color: #EAF2FF !important;
            border-color: #334B68 !important;
        }

        div[data-testid="stSelectbox"] div[data-baseweb="select"] * {
            color: #EAF2FF !important;
        }

        div[data-baseweb="popover"] ul {
            background-color: #0D1B2E !important;
        }

        div[data-baseweb="popover"] li {
            color: #EAF2FF !important;
        }

        /* Expanders */
        div[data-testid="stExpander"] details {
            background-color: #0B1729 !important;
            border-color: #334B68 !important;
        }

        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary p {
            color: #EAF2FF !important;
        }

        /* Alerts */
        div[data-testid="stAlert"] {
            background-color: #10243B !important;
            border: 1px solid #24506D !important;
            border-radius: 10px !important;
        }

        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] li {
            color: #DCEBFA !important;
        }

        /* Input labels */
        div[data-testid="stTextArea"] label,
        div[data-testid="stSelectbox"] label {
            color: #DCEBFA !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
