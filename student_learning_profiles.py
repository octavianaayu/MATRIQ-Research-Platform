"""MATRIQ Student Learning Profiles.

Exploratory, teacher-facing analysis of similarities among observations.
Cluster outputs are descriptive patterns, not diagnoses or validated student types.
"""
from __future__ import annotations

import html
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset_manager import get_active_dataset


GRADE_COLUMNS = {"G1", "G2", "G3"}
ID_HINTS = ("id", "student name", "name", "student_number", "student number", "record")
OUTCOME_HINTS = ("grade", "score", "mark", "exam", "final", "outcome", "target", "result")


def _callout(title: str, message: str, kind: str = "info") -> None:
    palette = {
        "info": ("#20c9df", "#102541", "#dcecff"),
        "warning": ("#f5b942", "#2b251b", "#f5dfb4"),
        "success": ("#37d6a0", "#102b2a", "#d8f8ec"),
    }
    accent, background, foreground = palette.get(kind, palette["info"])
    st.markdown(
        f"""
        <div style="background:{background};border:1px solid {accent}66;
        border-left:4px solid {accent};border-radius:10px;padding:14px 18px;
        margin:10px 0 16px;color:{foreground};line-height:1.6;">
          <strong style="color:{accent};">{html.escape(title)}</strong>
          <div style="margin-top:4px;color:{foreground};">{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _dark_table(frame: pd.DataFrame, max_rows: int = 30) -> None:
    """Small inline-styled HTML table to match MATRIQ's dark interface."""
    view = frame.head(max_rows).copy()
    parts = [
        '<div style="overflow-x:auto;border:1px solid #29415e;border-radius:10px;">',
        '<table style="width:100%;border-collapse:collapse;background:#0b1930;color:#dceaf8;">',
        '<thead><tr>',
    ]
    for col in view.columns:
        parts.append(
            f'<th style="padding:10px 12px;text-align:left;background:#14344e;'
            f'color:#8fe8f4;border-bottom:1px solid #29415e;">{html.escape(str(col))}</th>'
        )
    parts.append("</tr></thead><tbody>")
    for i, row in enumerate(view.itertuples(index=False, name=None)):
        bg = "#102541" if i % 2 else "#0b1930"
        parts.append("<tr>")
        for value in row:
            if pd.isna(value):
                value = "—"
            elif isinstance(value, (float, np.floating)):
                value = f"{value:.3f}"
            parts.append(
                f'<td style="padding:9px 12px;background:{bg};color:#dceaf8;'
                f'border-bottom:1px solid #233b56;">{html.escape(str(value))}</td>'
            )
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
    if len(frame) > max_rows:
        st.caption(f"Showing {max_rows} of {len(frame):,} rows.")


def _is_identifier(column: str) -> bool:
    name = str(column).strip().lower().replace("-", "_")
    return name in {"id", "student_id", "studentid", "index"} or any(
        hint in name for hint in ID_HINTS
    )


def _is_outcome_like(column: str) -> bool:
    name = str(column).strip().lower()
    return any(hint in name for hint in OUTCOME_HINTS)


def _prepare_features(
    frame: pd.DataFrame,
    selected_columns: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    data = frame[selected_columns].copy()
    # Drop columns that contain no usable values or only one distinct value.
    usable = [
        col for col in data.columns
        if data[col].notna().any() and data[col].nunique(dropna=True) > 1
    ]
    data = data[usable]
    numeric = data.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical = [c for c in data.columns if c not in numeric]
    return data, numeric, categorical


def _encode_features(data: pd.DataFrame, numeric: list[str], categorical: list[str]) -> np.ndarray:
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipe, categorical))
    processor = ColumnTransformer(transformers, remainder="drop")
    matrix = processor.fit_transform(data)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("The selected features still contain non-finite values after preprocessing.")
    return matrix


def _cluster_profile(original: pd.DataFrame, labels: np.ndarray, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    work = original.copy()
    work["Cluster"] = labels
    rows = []
    for cluster_id in sorted(np.unique(labels)):
        subset = work.loc[work["Cluster"] == cluster_id]
        row = {
            "Cluster": f"Cluster {cluster_id + 1}",
            "Observations": len(subset),
            "Share (%)": 100 * len(subset) / len(work),
        }
        for col in numeric:
            row[f"{col} · median"] = pd.to_numeric(subset[col], errors="coerce").median()
        for col in categorical:
            modes = subset[col].dropna().mode()
            if not modes.empty:
                row[f"{col} · common"] = str(modes.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _teacher_recommendations(
    feature_data: pd.DataFrame,
    labels: np.ndarray,
    numeric: list[str],
    categorical: list[str],
) -> pd.DataFrame:
    """Create cautious, evidence-linked prompts for teacher follow-up.

    Recommendations are triggered only by interpretable indicator patterns.
    They are prompts for professional review, not automatic interventions.
    """
    normalized = {str(col).strip().lower(): col for col in feature_data.columns}
    rows = []

    def numeric_col(*names):
        for name in names:
            if name in normalized and normalized[name] in numeric:
                return normalized[name]
        return None

    absences_col = numeric_col("absences", "absence", "days_absent", "days absent")
    failures_col = numeric_col("failures", "past_failures", "previous_failures")
    study_col = numeric_col("studytime", "study_time", "study time", "weekly_study_time")
    travel_col = numeric_col("traveltime", "travel_time", "travel time")

    for cluster_id in sorted(np.unique(labels)):
        subset_mask = labels == cluster_id
        subset = feature_data.loc[subset_mask]
        evidence, suggestions = [], []

        if absences_col:
            cluster_value = pd.to_numeric(subset[absences_col], errors="coerce").median()
            overall_value = pd.to_numeric(feature_data[absences_col], errors="coerce").median()
            if pd.notna(cluster_value) and pd.notna(overall_value) and cluster_value > overall_value:
                evidence.append(f"Higher median {absences_col} ({cluster_value:g} vs {overall_value:g} overall)")
                suggestions.append(
                    "Review attendance patterns privately and explore any practical or learning-related barriers before deciding on support."
                )

        if failures_col:
            cluster_value = pd.to_numeric(subset[failures_col], errors="coerce").median()
            overall_value = pd.to_numeric(feature_data[failures_col], errors="coerce").median()
            if pd.notna(cluster_value) and pd.notna(overall_value) and cluster_value > overall_value:
                evidence.append(f"Higher median recorded {failures_col} ({cluster_value:g} vs {overall_value:g} overall)")
                suggestions.append(
                    "Check prerequisite mathematics understanding with a short formative task, then consider focused revision or small-group support where needed."
                )

        if study_col:
            cluster_value = pd.to_numeric(subset[study_col], errors="coerce").median()
            overall_value = pd.to_numeric(feature_data[study_col], errors="coerce").median()
            if pd.notna(cluster_value) and pd.notna(overall_value) and cluster_value < overall_value:
                evidence.append(f"Lower median {study_col} ({cluster_value:g} vs {overall_value:g} overall)")
                if study_col.lower() == "studytime":
                    suggestions.append(
                        "Discuss realistic study routines and effective mathematics practice strategies with students; agree on a manageable next step rather than assuming low effort."
                    )
                else:
                    suggestions.append(
                        f"Discuss what the recorded {study_col} measure means in this dataset and whether a practical learning routine could help."
                    )

        if travel_col:
            cluster_value = pd.to_numeric(subset[travel_col], errors="coerce").median()
            overall_value = pd.to_numeric(feature_data[travel_col], errors="coerce").median()
            if pd.notna(cluster_value) and pd.notna(overall_value) and cluster_value > overall_value:
                evidence.append(f"Higher median {travel_col} ({cluster_value:g} vs {overall_value:g} overall)")
                suggestions.append(
                    "Ask whether travel schedules affect attendance, punctuality, or opportunities for extra support; avoid assuming that travel time causes learning difficulty."
                )

        # Optional categorical support indicators: make a supportive offer, not an assumption.
        for candidate in ("schoolsup", "school_support", "school support", "famsup", "family_support"):
            col = normalized.get(candidate)
            if col and col in categorical:
                modes = subset[col].dropna().astype(str).str.lower().mode()
                if not modes.empty and modes.iloc[0] in {"no", "0", "false"}:
                    label = "school support" if candidate in {"schoolsup", "school_support", "school support"} else "family support"
                    evidence.append(f"Most common recorded {col} value is '{modes.iloc[0]}'")
                    suggestions.append(
                        f"Check whether additional {label} would be welcome and appropriate; a recorded 'no' does not by itself indicate unmet need."
                    )
                break

        if not suggestions:
            evidence.append("No clear difference was detected by the available recommendation rules.")
            suggestions.append(
                "Review this cluster's indicator profile alongside classroom work, assessment evidence, and student voice. No targeted action is suggested by these indicators alone."
            )

        rows.append({
            "Cluster": f"Cluster {cluster_id + 1}",
            "Evidence from this dataset": " • ".join(evidence),
            "Suggested teacher follow-up": " ".join(dict.fromkeys(suggestions)),
        })

    return pd.DataFrame(rows)


def _plot_pca(matrix: np.ndarray, labels: np.ndarray) -> None:
    if matrix.shape[1] < 2:
        _callout("PCA unavailable", "At least two encoded feature dimensions are needed for a two-dimensional PCA plot.", "warning")
        return
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(matrix)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.patch.set_alpha(0)
    ax.set_facecolor((0, 0, 0, 0))
    scatter = ax.scatter(
        coordinates[:, 0], coordinates[:, 1],
        c=labels, cmap="viridis", s=38, alpha=0.82, edgecolors="none"
    )
    ax.set_xlabel(f"Principal component 1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)", color="#9CB2CC")
    ax.set_ylabel(f"Principal component 2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)", color="#9CB2CC")
    ax.set_title("Exploratory view of clustered observations", color="#EAF4FF", pad=12)
    ax.tick_params(colors="#9CB2CC")
    ax.grid(alpha=0.14, color="#8AA4C2")
    for spine in ax.spines.values():
        spine.set_color((0.45, 0.58, 0.72, 0.25))
    legend = ax.legend(*scatter.legend_elements(), title="Cluster", facecolor="#102541", edgecolor="#29415e")
    for text in legend.get_texts():
        text.set_color("#dceaf8")
    legend.get_title().set_color("#dceaf8")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        f"The first two components explain {pca.explained_variance_ratio_.sum() * 100:.1f}% "
        "of the variance in the encoded feature matrix. PCA axes are mathematical summaries, not educational scales."
    )


def render_student_learning_profiles() -> None:
    """Render the Student Learning Profiles module."""
    # Use the same HTML rendering path and shared hero classes as Dataset Explorer & EDA.
    st.html(
        """
        <div class="hero-label">MATRIQ RESEARCH PLATFORM · LEARNING PATTERNS</div>
        <h1 class="hero-title">Student Learning Profiles</h1>
        <div class="hero-description">
          Explore similarities in educational indicators, examine cluster characteristics,
          and translate descriptive patterns into questions for teacher review.
        </div>
        """
    )

    frame, dataset_label = get_active_dataset()
    if frame.empty:
        _callout("No data available", "Select a dataset with observations before starting profile analysis.", "warning")
        return

    st.markdown("### Active dataset")
    st.caption(f"{dataset_label} · {len(frame):,} observations × {len(frame.columns):,} columns")

    # Normalize display labels while retaining original column names for analysis.
    columns = frame.columns.astype(str).tolist()
    frame = frame.copy()
    frame.columns = columns

    numeric_all = frame.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    if len(frame) < 8:
        _callout("Dataset too small", "At least 8 observations are recommended for exploratory clustering. No model has been run.", "warning")
        return

    st.markdown("### 1 · Configure learning indicators")
    st.write(
        "Choose the variables that describe the observations. Identifiers should not be used as learning indicators. "
        "For early-identification analysis, avoid variables recorded only after the outcome."
    )

    uci_math = "UCI Student Performance" in str(dataset_label) and "Mathematics" in str(dataset_label)
    suggested = []
    excluded = []
    for col in columns:
        if _is_identifier(col):
            excluded.append(col)
            continue
        if uci_math and col.upper() in GRADE_COLUMNS:
            excluded.append(col)
            continue
        if not uci_math and _is_outcome_like(col):
            excluded.append(col)
            continue
        if frame[col].nunique(dropna=True) > 1:
            suggested.append(col)

    if uci_math:
        _callout(
            "Early-identification safeguard",
            "G1, G2, and G3 are excluded from the default clustering inputs. This avoids using prior/target mathematics grades to construct profiles intended to explore non-grade educational indicators.",
        )
    else:
        _callout(
            "Feature selection reminder",
            "Identifier-like and possible outcome/grade columns are excluded from the suggested feature list. Review the selected indicators carefully for your dataset and research question.",
        )

    default_features = [c for c in suggested if c in numeric_all]
    if not default_features:
        default_features = suggested[:]
    selected_features = st.multiselect(
        "Select learning indicators",
        options=suggested,
        default=default_features,
        key="slp_feature_selection",
        help="You may include numeric and categorical indicators. Constant and entirely missing columns are removed during preprocessing.",
    )

    with st.expander("Review excluded columns"):
        st.write(", ".join(excluded) if excluded else "No columns were automatically excluded.")
        st.caption("Automatic exclusions are safeguards, not a substitute for checking the meaning and timing of each variable.")

    if len(selected_features) < 2:
        _callout("Select more indicators", "Choose at least two non-constant indicators to discover multivariable patterns.", "warning")
        return

    feature_data, numeric_cols, categorical_cols = _prepare_features(frame, selected_features)
    if feature_data.shape[1] < 2:
        _callout("Insufficient feature variation", "Choose at least two usable variables with more than one observed value.", "warning")
        return

    st.caption(
        f"Selected for analysis: {len(numeric_cols)} numeric and {len(categorical_cols)} categorical indicators."
    )

    st.markdown("### 2 · Choose a clustering method")
    method_col, cluster_col = st.columns([1.35, 1])
    with method_col:
        method = st.selectbox(
            "Clustering algorithm",
            ["K-Means", "Hierarchical (Agglomerative)"],
            key="slp_algorithm",
        )
    with cluster_col:
        max_k = min(8, len(feature_data) - 1)
        cluster_count = st.slider(
            "Number of clusters",
            min_value=2,
            max_value=max(2, max_k),
            value=min(3, max(2, max_k)),
            key="slp_cluster_count",
        )

    try:
        matrix = _encode_features(feature_data, numeric_cols, categorical_cols)
        if matrix.shape[0] < 3 or matrix.shape[1] < 2:
            _callout("Insufficient encoded data", "The selected features do not provide enough variation for clustering.", "warning")
            return
        if method == "K-Means":
            model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
            labels = model.fit_predict(matrix)
        else:
            model = AgglomerativeClustering(n_clusters=cluster_count, linkage="ward")
            labels = model.fit_predict(matrix)

        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            _callout("Only one cluster was produced", "Try different features or a different cluster count. No profile interpretation is shown for a single cluster.", "warning")
            return

        counts = pd.Series(labels).value_counts().sort_index()
        silhouette = None
        if 1 < len(unique_labels) < len(matrix):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                silhouette = silhouette_score(matrix, labels)

        st.markdown("### 3 · Profile overview")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Observations", f"{len(frame):,}")
        metric_cols[1].metric("Indicators used", f"{feature_data.shape[1]}")
        metric_cols[2].metric("Clusters found", f"{len(unique_labels)}")
        metric_cols[3].metric("Silhouette score", f"{silhouette:.3f}" if silhouette is not None else "N/A")

        overview_tab, pattern_tab, cluster_tab, individual_tab = st.tabs(
            ["Overview", "Learning patterns", "Cluster interpretation", "Observation view"]
        )

        with overview_tab:
            _callout(
                "Exploratory result",
                f"{method} grouped {len(frame):,} observations into {len(unique_labels)} clusters using the selected indicators. Cluster membership is relative to this dataset and this configuration.",
                "success",
            )
            distribution = pd.DataFrame({
                "Cluster": [f"Cluster {i + 1}" for i in counts.index],
                "Observations": counts.values,
                "Share (%)": (counts.values / len(labels) * 100).round(1),
            })
            _dark_table(distribution)
            _plot_pca(matrix, labels)

        with pattern_tab:
            st.markdown("#### Cluster size")
            size_frame = distribution.set_index("Cluster")
            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_alpha(0)
            ax.set_facecolor((0, 0, 0, 0))
            bars = ax.bar(size_frame.index, size_frame["Observations"], color="#20bcd4")
            ax.set_ylabel("Number of observations", color="#9CB2CC")
            ax.set_title("Observation distribution across clusters", color="#EAF4FF")
            ax.tick_params(colors="#9CB2CC")
            ax.grid(axis="y", alpha=0.14, color="#8AA4C2")
            for spine in ax.spines.values():
                spine.set_color((0.45, 0.58, 0.72, 0.25))
            for bar, value in zip(bars, size_frame["Observations"]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), str(int(value)),
                        ha="center", va="bottom", color="#dceaf8")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown("#### Numeric indicator comparison")
            if numeric_cols:
                medians = feature_data.copy()
                medians["Cluster"] = [f"Cluster {i + 1}" for i in labels]
                comparison = medians.groupby("Cluster")[numeric_cols].median().T
                comparison.columns.name = None
                _dark_table(comparison.reset_index(names="Indicator"))
            else:
                _callout("No numeric indicators", "Select at least one numeric indicator to compare numeric medians.")

        with cluster_tab:
            st.markdown("#### What distinguishes each cluster?")
            profile = _cluster_profile(feature_data, labels, numeric_cols, categorical_cols)
            _dark_table(profile)
            st.caption(
                "Numeric values are cluster medians; categorical values are the most common observed category. "
                "These summaries describe differences in this dataset and do not establish causes."
            )
            _callout(
                "Interpretation principle",
                "Use the indicators to describe patterns (for example, comparatively higher absences or lower study time). Do not label a cluster as a fixed student type or infer motivation, ability, or personal circumstances from the cluster alone.",
                "warning",
            )

        with individual_tab:
            st.markdown("#### Explore one observation")
            observation_index = st.number_input(
                "Observation number",
                min_value=1,
                max_value=len(feature_data),
                value=1,
                step=1,
                key="slp_observation_number",
            )
            row_position = int(observation_index) - 1
            row_cluster = int(labels[row_position])
            st.metric("Assigned cluster", f"Cluster {row_cluster + 1}")
            row_view = feature_data.iloc[[row_position]].T.reset_index()
            row_view.columns = ["Indicator", "Recorded value"]
            _dark_table(row_view, max_rows=40)
            st.caption(
                "The observation number is a temporary row position for this analysis, not a student identity. "
                "Avoid using identifiable student records unless you have appropriate authorization."
            )

        st.markdown("### Research interpretation")
        st.markdown("#### Teacher recommendations and next steps")
        recommendations = _teacher_recommendations(
            feature_data, labels, numeric_cols, categorical_cols
        )
        for _, recommendation in recommendations.iterrows():
            st.markdown(f"**{recommendation['Cluster']}**")
            _callout(
                "Evidence to review",
                recommendation["Evidence from this dataset"],
                "info",
            )
            _callout(
                "Suggested teacher follow-up",
                recommendation["Suggested teacher follow-up"],
                "success",
            )

        _callout(
            "Professional judgment remains essential",
            "These suggestions are generated from observed differences in the selected dataset. They are prompts for further conversation and evidence gathering—not diagnoses, causal explanations, or automatic intervention decisions. Teachers should verify each pattern using classroom assessments, student voice, and relevant context.",
            "warning",
        )

    except Exception as exc:
        _callout(
            "Analysis could not be completed",
            f"{type(exc).__name__}: {exc}. Review data types, missingness, selected indicators, and the number of observations.",
            "warning",
        )
