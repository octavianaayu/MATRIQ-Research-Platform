"""MATRIQ — Explainable Risk Prediction.

Uses a fitted classification pipeline from Model Evaluation & Optimization when
available. If the evaluation hand-off is absent, provides a clearly labelled
local training path so the module remains usable rather than showing a dead end.
"""
from __future__ import annotations

from datetime import datetime
from html import escape
from io import BytesIO
import uuid

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

try:
    import shap
except Exception:
    shap = None

CURRENT_KEY = "matriq_xai_current"
REPORTS_KEY = "matriq_xai_reports"
FEEDBACK_KEY = "matriq_xai_feedback"
LOCAL_KEY = "matriq_xai_local_model"


def callout(title, message, color="#20c9df"):
    st.markdown(
        f"<div style='background:#10263f;border:1px solid {color}66;"
        f"border-left:4px solid {color};border-radius:12px;padding:13px 16px;"
        f"margin:10px 0;color:#d9e8f8'><b style='color:{color}'>"
        f"{escape(str(title))}</b><div>{escape(str(message))}</div></div>",
        unsafe_allow_html=True,
    )


def dark_table(data):
    if data is None or data.empty:
        st.caption("No data available.")
        return
    frame = data.copy()
    for col in frame.columns:
        frame[col] = frame[col].map(
            lambda v: "—" if pd.isna(v) else f"{v:.4f}"
            if isinstance(v, (float, np.floating)) else str(v)
        )
    headers = "".join(f"<th>{escape(str(c))}</th>" for c in frame.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
        for row in frame.itertuples(index=False, name=None)
    )
    st.markdown(
        """<style>
        .xai-table-wrap{overflow-x:auto;border:1px solid #24415f;border-radius:11px;background:#0b1930}
        .xai-table-wrap table{width:100%;border-collapse:collapse;color:#dce9f8;font-size:.9rem}
        .xai-table-wrap th{background:#12304b;color:#62dced;text-align:left;padding:10px}
        .xai-table-wrap td{padding:9px 10px;border-top:1px solid #1e3852}
        .xai-table-wrap tr:nth-child(even){background:#10233c}
        </style><div class='xai-table-wrap'><table><thead><tr>"""
        + headers + "</tr></thead><tbody>" + rows + "</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _active_dataset():
    from dataset_manager import get_active_dataset
    return get_active_dataset()


def _evaluation_handoff(dataset_name):
    """Return evaluated model registry only when all context checks pass."""
    context = st.session_state.get("matriq_eval_context")
    models = st.session_state.get("matriq_eval_models", {})
    results = st.session_state.get("matriq_eval_results")
    if not isinstance(context, dict) or not isinstance(models, dict) or not models:
        return None, None, "No fitted evaluation context was found in this Streamlit session."
    if context.get("dataset") != dataset_name:
        return None, None, (
            f"The last evaluation used '{context.get('dataset')}', while the active dataset is "
            f"'{dataset_name}'. Run evaluation for the active dataset or use the local training option below."
        )
    if context.get("task") != "classification":
        return None, None, "The last evaluation was not a classification experiment."
    if results is not None and "Error" in results.columns:
        failed = set(results.loc[results["Error"].notna(), "Model"].astype(str))
        models = {name: model for name, model in models.items() if name not in failed}
    if not models:
        return None, None, "No successfully fitted classification pipeline is available."
    return context, models, None


def _local_training_panel(df, dataset_name):
    """Train a single explicitly exploratory classifier if evaluation state is absent."""
    from model_evaluation import _prep_xy, _models

    st.markdown("### Prepare a classification model")
    callout(
        "Evaluation hand-off not available",
        "You can still use this workspace. Configure and train a local classification model below. "
        "This model is exploratory and is not presented as a completed Model Evaluation experiment.",
        "#ffbd45",
    )
    cols = df.columns.astype(str).tolist()
    default_target = "G3" if "G3" in cols else cols[-1]
    use_g3 = "G3" in cols and pd.api.types.is_numeric_dtype(df["G3"])
    derive = st.checkbox(
        "Create an underachievement target from G3 (provisional threshold)",
        value=use_g3,
        key="xai_local_derive_g3",
        disabled=not use_g3,
    )
    work = df.copy()
    if derive:
        threshold = st.number_input(
            "G3 threshold", min_value=0.0, max_value=20.0, value=10.0,
            step=0.5, key="xai_local_threshold",
        )
        target = "MATRIQ_underachievement_label"
        work[target] = np.where(
            pd.to_numeric(work["G3"], errors="coerce") < threshold,
            "Below threshold", "At/above threshold"
        )
        candidates = [c for c in cols if c not in {"G1", "G2", "G3"}]
        callout(
            "UCI early-identification safeguard",
            "G1, G2 and G3 are excluded from predictors. The threshold is provisional; "
            "G3=0 observations require separate investigation.",
            "#ffbd45",
        )
    else:
        target = st.selectbox(
            "Classification target", cols,
            index=cols.index(default_target), key="xai_local_target",
        )
        candidates = [c for c in cols if c != target]
    default_features = [c for c in candidates if not any(t in c.lower() for t in ("id", "index"))]
    features = st.multiselect(
        "Predictor variables", candidates, default=default_features,
        key="xai_local_features",
    )
    available_names = [name for name, _ in _models("classification", 42)]
    # Keep the majority-class baseline available for comparison, but do not
    # make it the default student-level predictive model.
    names = [name for name in available_names if "baseline" not in name.lower() and "majority" not in name.lower()]
    names += [name for name in available_names if name not in names]
    model_name = st.selectbox("Classification algorithm", names, index=0, key="xai_local_algorithm_v2")
    if "baseline" in model_name.lower() or "majority" in model_name.lower():
        callout(
            "Benchmark model selected",
            "The majority-class baseline predicts the dominant class and is useful as a reference, "
            "but it is not a meaningful individual risk-discrimination model.",
            "#ffbd45",
        )
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, key="xai_local_seed")

    if st.button("Train model and open prediction workspace", type="primary", key="xai_local_train"):
        try:
            if not features:
                raise ValueError("Select at least one predictor.")
            X, y, pre = _prep_xy(work, target, features, "classification")
            X_train, X_hold, y_train, y_hold = train_test_split(
                X, y, test_size=0.2, random_state=int(seed), stratify=y
            )
            model_map = dict(_models("classification", int(seed)))
            estimator = model_map[model_name]
            if estimator is None:
                raise ValueError("The selected estimator is unavailable.")
            pipeline = Pipeline([("preprocess", clone(pre)), ("model", clone(estimator))])
            with st.spinner("Training the selected classification model..."):
                pipeline.fit(X_train, y_train)
            hold_pred = pipeline.predict(X_hold)
            local_context = {
                "task": "classification", "target": target, "features": list(features),
                "dataset": dataset_name, "X_train": X_train.copy(), "y_train": y_train.copy(),
                "X_val": X_hold.copy(), "y_val": y_hold.copy(), "seed": int(seed),
                "local_only": True,
            }
            st.session_state[LOCAL_KEY] = {
                "context": local_context,
                "models": {model_name: pipeline},
                "summary": {
                    "holdout_accuracy": float(accuracy_score(y_hold, hold_pred)),
                    "holdout_f1_weighted": float(f1_score(y_hold, hold_pred, average="weighted", zero_division=0)),
                },
            }
            st.session_state.pop(CURRENT_KEY, None)
            st.success("Model trained. Continue below to generate predictions.")
            st.rerun()
        except Exception as exc:
            callout("Could not train model", f"{type(exc).__name__}: {exc}", "#ffbd45")
    return st.session_state.get(LOCAL_KEY)


def _encoded_feature_names(preprocessor, original_features, n_columns):
    """Get names for the numeric matrix produced by the fitted preprocessing step."""
    try:
        names = list(preprocessor.get_feature_names_out())
        if len(names) == n_columns:
            return [str(name) for name in names]
    except Exception:
        pass
    return [f"encoded_feature_{i + 1}" for i in range(n_columns)]


def _source_feature(encoded_name, original_features):
    """Map a transformed column (including one-hot columns) to its source predictor."""
    cleaned = str(encoded_name)
    for prefix in ("num__", "cat__", "remainder__"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    matches = [
        feature for feature in original_features
        if cleaned == feature or cleaned.startswith(f"{feature}_")
    ]
    return max(matches, key=len) if matches else cleaned


def _shap_explanation(pipeline, background, row, features, predicted_class, classes, global_view=False):
    """Explain the fitted model in transformed numeric feature space.

    SHAP receives the output of the fitted preprocessing transformer, never the
    original mixed string/numeric DataFrame. Contributions are then grouped back
    to their source predictors for reporting.
    """
    if shap is None:
        callout("SHAP is not installed", "Install it with: python -m pip install shap", "#ffbd45")
        return
    if not hasattr(pipeline, "predict_proba"):
        callout("SHAP unavailable", "This model does not expose predict_proba; no SHAP result is shown.", "#ffbd45")
        return
    try:
        if not isinstance(pipeline, Pipeline) or "preprocess" not in pipeline.named_steps:
            raise ValueError("The selected model does not contain the expected fitted preprocessing pipeline.")

        preprocessor = pipeline.named_steps["preprocess"]
        estimator = pipeline.named_steps.get("model", pipeline.steps[-1][1])

        # Transform raw categorical/numeric inputs before passing them to SHAP.
        background_raw = background.loc[:, features].copy()
        if len(background_raw) > 30:
            background_raw = background_raw.sample(30, random_state=42)
        sample_raw = (
            background.loc[:, features].sample(min(20, len(background)), random_state=42)
            if global_view else row.loc[:, features].copy()
        )
        background_transformed = preprocessor.transform(background_raw)
        sample_transformed = preprocessor.transform(sample_raw)

        # SHAP's permutation masker operates on numeric arrays. This avoids
        # string subtraction errors from raw categorical columns.
        bg_array = (
            background_transformed.toarray()
            if hasattr(background_transformed, "toarray")
            else np.asarray(background_transformed)
        ).astype(float, copy=False)
        sample_array = (
            sample_transformed.toarray()
            if hasattr(sample_transformed, "toarray")
            else np.asarray(sample_transformed)
        ).astype(float, copy=False)
        if bg_array.ndim != 2 or sample_array.ndim != 2:
            raise ValueError("Preprocessing did not produce a two-dimensional feature matrix.")
        if bg_array.shape[1] == 0:
            raise ValueError("The fitted preprocessing pipeline produced no model features.")

        encoded_names = _encoded_feature_names(preprocessor, features, bg_array.shape[1])
        with st.spinner("Calculating SHAP values from the fitted preprocessing pipeline..."):
            explainer = shap.Explainer(
                estimator.predict_proba,
                bg_array,
                feature_names=encoded_names,
                algorithm="permutation",
            )
            max_evals = max(2 * bg_array.shape[1] + 1, 100)
            result = explainer(sample_array, max_evals=max_evals)

        values = np.asarray(result.values)
        model_classes = [str(value) for value in getattr(estimator, "classes_", classes)]
        if values.ndim == 2:
            # Single-output explanation: valid only when the estimator has one
            # probability output, otherwise class-specific attribution is ambiguous.
            if len(model_classes) != 1:
                raise ValueError(f"SHAP returned a single output for a {len(model_classes)}-class model.")
            values = values[:, :, np.newaxis]
        if values.ndim != 3:
            raise ValueError(f"Unexpected SHAP output dimensions: {values.shape}")
        if values.shape[1] != len(encoded_names):
            raise ValueError("SHAP columns do not align with the transformed model features.")
        if values.shape[2] != len(model_classes):
            raise ValueError("SHAP outputs do not align with the model's class order.")

        source_names = [_source_feature(name, features) for name in encoded_names]
        unique_sources = list(dict.fromkeys(source_names))

        if global_view:
            # Aggregate absolute encoded-column contributions by original
            # predictor, then average over observations and output classes.
            rows = []
            for source in unique_sources:
                positions = [i for i, name in enumerate(source_names) if name == source]
                score = float(np.mean(np.sum(np.abs(values[:, positions, :]), axis=1)))
                rows.append({"Predictor": source, "Mean |SHAP value|": score,
                             "Encoded columns": len(positions)})
            importance = pd.DataFrame(rows).sort_values("Mean |SHAP value|", ascending=False)
            dark_table(importance)
            plot = importance.sort_values("Mean |SHAP value|")
            fig, ax = plt.subplots(figsize=(8, max(3, min(6, .38 * len(plot) + 1))))
            fig.patch.set_facecolor("#081426")
            ax.set_facecolor("#0b1b31")
            ax.barh(plot["Predictor"], plot["Mean |SHAP value|"], color="#20c9df")
            ax.tick_params(colors="#d8e7f7", labelsize=8)
            ax.set_xlabel("Mean absolute SHAP contribution (probability scale)", color="#c7d8eb")
            ax.set_title("Global contribution magnitude", color="#e4efff")
            for spine in ax.spines.values():
                spine.set_color("#34516e")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption(
                "Importance is aggregated from transformed columns to their original predictors. "
                "It summarizes this fitted model's probability outputs; it does not establish causation."
            )
            return

        class_labels = [str(value) for value in classes]
        if str(predicted_class) not in class_labels:
            raise ValueError("Predicted class is not in the model's class order.")
        class_idx = class_labels.index(str(predicted_class))
        if class_idx >= values.shape[2]:
            raise ValueError("The selected prediction class does not match the SHAP output class order.")

        encoded_contributions = values[0, :, class_idx]
        grouped = []
        raw_values = row.iloc[0]
        for source in unique_sources:
            positions = [i for i, name in enumerate(source_names) if name == source]
            grouped.append({
                "Predictor": source,
                "Observed value": str(raw_values[source]) if source in raw_values.index else "Encoded",
                "SHAP contribution": float(np.sum(encoded_contributions[positions])),
                "Encoded columns": len(positions),
            })
        explanation = pd.DataFrame(grouped)
        explanation["Magnitude"] = explanation["SHAP contribution"].abs()
        explanation = explanation.sort_values("Magnitude", ascending=False)
        dark_table(explanation[["Predictor", "Observed value", "SHAP contribution", "Encoded columns"]])

        plot = explanation.sort_values("SHAP contribution")
        fig, ax = plt.subplots(figsize=(8, max(3, min(6, .38 * len(plot) + 1))))
        fig.patch.set_facecolor("#081426")
        ax.set_facecolor("#0b1b31")
        ax.barh(
            plot["Predictor"], plot["SHAP contribution"],
            color=["#ffbd45" if value < 0 else "#27d9a2" for value in plot["SHAP contribution"]],
        )
        ax.axvline(0, color="#d7e5f5", linewidth=.8)
        ax.tick_params(colors="#d8e7f7", labelsize=8)
        ax.set_xlabel("Grouped SHAP contribution to predicted-class probability", color="#c7d8eb")
        ax.set_title(f"Contributions toward {predicted_class}", color="#e4efff")
        for spine in ax.spines.values():
            spine.set_color("#34516e")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(
            "Positive contributions increase the model output for the predicted class; negative "
            "contributions decrease it. Categorical one-hot columns are grouped by their original "
            "predictor. These are model associations, not causal effects."
        )

        numeric_rows = []
        for feature in features:
            if feature in background.columns and pd.api.types.is_numeric_dtype(background[feature]):
                series = pd.to_numeric(background[feature], errors="coerce")
                numeric_rows.append({
                    "Predictor": feature,
                    "Observed": pd.to_numeric(row.iloc[0][feature], errors="coerce"),
                    "Training mean": series.mean(),
                    "Training median": series.median(),
                })
        if numeric_rows:
            st.markdown("**Numeric profile compared with training data**")
            dark_table(pd.DataFrame(numeric_rows))
    except Exception as exc:
        callout("SHAP calculation unavailable", f"{type(exc).__name__}: {exc}", "#ffbd45")


def _report_text(report):
    lines = ["MATRIQ — EXPLAINABLE RISK PREDICTION REPORT"]
    for key in ("id", "created_at", "assessment_type", "record_reference", "dataset", "model", "target", "prediction", "probability_text"):
        lines.append(f"{key.replace('_', ' ').title()}: {report.get(key, '—')}")
    lines += ["", "Predictor values:"]
    lines += [f"- {k}: {v}" for k, v in report.get("feature_values", {}).items()]
    lines += ["", f"Teacher judgment: {report.get('teacher_judgment', 'Not recorded')}",
              f"Teacher notes: {report.get('teacher_notes', '')}",
              f"Follow-up: {report.get('follow_up', '')}", "",
              "Decision-support information only; not a diagnosis or causal explanation."]
    return "\n".join(lines)


def _pdf_bytes(report):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.units import mm
        buffer = BytesIO(); doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm)
        styles = getSampleStyleSheet()
        story = [Paragraph("MATRIQ — Explainable Risk Prediction Report", styles["Title"]), Spacer(1, 8)]
        for key in ("created_at", "assessment_type", "record_reference", "dataset", "model", "target", "prediction", "probability_text"):
            story.append(Paragraph(f"<b>{escape(key.replace('_',' ').title())}:</b> {escape(str(report.get(key,'—')))}", styles["BodyText"]))
        table_data = [["Predictor", "Observed value"]] + [[str(k), str(v)] for k,v in report.get("feature_values", {}).items()]
        table = Table(table_data, repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12304b")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.grey),("FONTSIZE",(0,0),(-1,-1),8)]))
        story += [Spacer(1,8), table, Spacer(1,8)]
        for title,key in (("Teacher judgment","teacher_judgment"),("Teacher notes","teacher_notes"),("Follow-up considerations","follow_up")):
            story.append(Paragraph(f"<b>{title}:</b> {escape(str(report.get(key,'')))}", styles["BodyText"]))
        doc.build(story); return buffer.getvalue()
    except Exception:
        return None


def render_explainable_risk_prediction():
    st.html("""<div class="hero-label">MATRIQ RESEARCH PLATFORM · EXPLAINABLE AI</div>
        <h1 class="hero-title">Explainable Risk Prediction</h1>
        <div class="hero-description">Translate classification outputs into transparent student-level evidence for teacher reflection—not automated judgments.</div>"""
           )
    try:
        df, dataset_name = _active_dataset()
    except Exception as exc:
        callout("Dataset unavailable", f"{type(exc).__name__}: {exc}", "#ffbd45"); return
    if df is None or df.empty:
        callout("No active dataset", "Choose a dataset in the dataset selector above.", "#ffbd45"); return

    context, models, handoff_error = _evaluation_handoff(dataset_name)
    source = "Evaluated model"
    local = None
    if handoff_error:
        local = _local_training_panel(df, dataset_name)
        if not local:
            callout("Prediction workspace", "After training a model above, its prediction controls will appear here.", "#20c9df")
            return
        context, models = local["context"], local["models"]
        source = "Local exploratory model (not a completed evaluation experiment)"

    features = list(context.get("features", []))
    if not features or any(f not in df.columns for f in features):
        callout("Configuration mismatch", "The selected predictors do not match the active dataset. Re-run the evaluation or local training step.", "#ffbd45"); return
    if context.get("target") == "MATRIQ_underachievement_label" and "G3" in df.columns:
        callout("UCI research safeguard", "G1, G2 and G3 must remain excluded from early-identification predictors. The G3 threshold is provisional, and G3=0 observations require investigation.", "#ffbd45")

    st.markdown("### 1 · Prediction overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Active dataset", str(dataset_name)[:24]); c2.metric("Records", f"{len(df):,}")
    c3.metric("Predictors", len(features)); c4.metric("Task", "Classification")
    st.caption(f"Model source: {source} · Target: {context['target']} · Predictors: {', '.join(features)}")
    model_names = list(models)
    preferred = st.session_state.get("me_inspect_model")
    model_name = st.selectbox("Classification model", model_names,
        index=model_names.index(preferred) if preferred in model_names else 0, key="xai_model_choice")
    pipeline = models[model_name]
    if local:
        dark_table(pd.DataFrame([{"Holdout accuracy (exploratory)": local["summary"]["holdout_accuracy"],
                                  "Holdout weighted F1 (exploratory)": local["summary"]["holdout_f1_weighted"]}]))
    if st.button("Refresh prediction workspace", key="xai_refresh"):
        st.session_state.pop(CURRENT_KEY, None); st.rerun()

    st.markdown("### 2 · Student risk assessment")
    mode = st.radio("Assessment mode", ["Existing dataset record", "Hypothetical profile"], horizontal=True, key="xai_assessment_mode")
    if mode == "Existing dataset record":
        eligible = df.dropna(subset=features)
        if eligible.empty:
            callout("No complete records", "No records contain all selected predictors.", "#ffbd45"); return
        index = st.selectbox("Anonymized record reference", eligible.index.tolist(),
                             format_func=lambda x: f"Record {x}", key="xai_record_choice")
        row = eligible.loc[[index], features].copy(); reference = f"Record {index}"; assessment_type = "Existing dataset record"
    else:
        st.caption("Hypothetical values are temporary; they are not appended to the dataset or counted as real students.")
        values = {}; cols = st.columns(2)
        for i, feature in enumerate(features):
            series = df[feature]
            with cols[i % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    nums = pd.to_numeric(series, errors="coerce").dropna()
                    default = float(nums.median()) if not nums.empty else 0.0
                    lo, hi = (float(nums.min()), float(nums.max())) if not nums.empty else (default-100, default+100)
                    if lo == hi: values[feature] = st.number_input(feature, value=default, key=f"xai_hyp_{feature}")
                    else: values[feature] = st.number_input(feature, min_value=lo, max_value=hi, value=min(max(default,lo),hi), key=f"xai_hyp_{feature}")
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist()) or ["Unknown"]
                    values[feature] = st.selectbox(feature, options, key=f"xai_hyp_{feature}")
        row = pd.DataFrame([values], columns=features); reference = "Hypothetical profile"; assessment_type = "Hypothetical"

    if st.button("Generate prediction", type="primary", key="xai_generate_prediction"):
        try:
            pred = str(pipeline.predict(row)[0])
            raw_classes = list(getattr(pipeline, "classes_", []))
            classes = [str(x) for x in raw_classes]
            probs = None
            if hasattr(pipeline, "predict_proba"):
                try:
                    p = pipeline.predict_proba(row)[0]
                    probs = {str(k): float(v) for k,v in zip(raw_classes,p)}
                except Exception: probs = None
            st.session_state[CURRENT_KEY] = {
                "prediction": pred, "classes": classes, "probabilities": probs, "row": row.copy(),
                "record_reference": reference, "assessment_type": assessment_type,
                "dataset": dataset_name, "model": model_name, "target": context["target"],
                "features": features, "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_source": source,
            }
        except Exception as exc:
            callout("Prediction failed", f"{type(exc).__name__}: {exc}", "#ffbd45")

    current = st.session_state.get(CURRENT_KEY)
    if current and (current["dataset"] != dataset_name or current["model"] != model_name or current["features"] != features):
        st.session_state.pop(CURRENT_KEY, None); current = None
    if current is None:
        callout("Ready for assessment", "Choose a record or enter a hypothetical profile, then click Generate prediction.")
        return
    probs = current["probabilities"]
    left,right = st.columns([1,2]); left.metric("Predicted category", current["prediction"])
    if probs and current["prediction"] in probs:
        right.write(f"Predicted-class model probability: **{probs[current['prediction']]:.1%}**")
        dark_table(pd.DataFrame([{"Class":k,"Model probability":v} for k,v in probs.items()]))
    else: right.write("A usable class probability is not available for this estimator.")
    callout("Interpret with care", "A probability is a model score, not necessarily calibrated certainty. A prediction is not a diagnosis or permanent label.", "#ffbd45")

    background = context.get("X_train")
    if background is None or len(background) == 0:
        callout("Explanation background unavailable", "The model's training records were not retained; SHAP explanations cannot be calculated.", "#ffbd45")
    else:
        st.markdown("### 3 · Global explainability")
        _shap_explanation(pipeline, background, current["row"], features, current["prediction"], current["classes"], True)
        st.markdown("### 4 · Individual prediction explanation")
        _shap_explanation(pipeline, background, current["row"], features, current["prediction"], current["classes"], False)

    st.markdown("### 5 · Teacher decision support")
    st.write("Use this output as a prompt for professional reflection. Review recent work, classroom participation, learning context, and whether the data are current and complete.")
    for q in ("Does recent classroom evidence support or differ from this model output?", "Could missing context or data quality affect this prediction?", "Which mathematics concept or task would be useful to review?", "What supportive and proportionate action is appropriate?"):
        st.markdown(f"- {q}")
    feedback_key = f"{dataset_name}|{model_name}|{current['record_reference']}"
    old = st.session_state.get(FEEDBACK_KEY, {}).get(feedback_key, {})
    choices = ["Not reviewed", "Agree", "Partially agree", "Disagree"]
    judgment = st.radio("Teacher interpretation", choices,
                        index=choices.index(old.get("judgment", "Not reviewed")), horizontal=True, key="xai_teacher_judgment")
    notes = st.text_area("Teacher observations (avoid identifiable or sensitive details)", value=old.get("notes", ""), key="xai_teacher_notes")
    follow = st.text_area("Possible follow-up considerations", value=old.get("follow_up", ""), key="xai_teacher_followup")
    if st.button("Save teacher feedback", key="xai_save_feedback"):
        st.session_state.setdefault(FEEDBACK_KEY,{})[feedback_key] = {
            "judgment":judgment,"notes":notes,"follow_up":follow,
            "updated_at":datetime.now().isoformat(timespec="seconds")}
        st.success("Teacher feedback saved for this session.")
    if feedback_key in st.session_state.get(FEEDBACK_KEY,{}) and st.button("Delete teacher feedback", key="xai_delete_feedback"):
        st.session_state[FEEDBACK_KEY].pop(feedback_key,None); st.rerun()

    st.markdown("### 6 · Prediction report")
    st.caption("Generate a report manually. Each report stores a snapshot of the model, dataset, prediction, and feature values at creation.")
    if st.button("Generate and save report snapshot", type="primary", key="xai_save_report"):
        fb = st.session_state.get(FEEDBACK_KEY,{}).get(feedback_key,{})
        report = {
            "id":uuid.uuid4().hex[:10].upper(),"created_at":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "assessment_type":current["assessment_type"],"record_reference":current["record_reference"],
            "dataset":current["dataset"],"model":current["model"],"model_source":current["model_source"],
            "target":current["target"],"prediction":current["prediction"],
            "probability_text":f"{probs[current['prediction']]:.1%}" if probs and current["prediction"] in probs else "Not available",
            "feature_values":{k:str(v) for k,v in current["row"].iloc[0].to_dict().items()},
            "teacher_judgment":fb.get("judgment","Not recorded"),"teacher_notes":fb.get("notes",""),"follow_up":fb.get("follow_up","")}
        st.session_state.setdefault(REPORTS_KEY,[]).append(report)
        st.success(f"Report {report['id']} saved in this session.")
    reports = st.session_state.get(REPORTS_KEY,[])
    if reports:
        idx = st.selectbox("Saved report snapshots", range(len(reports)),
            format_func=lambda i:f"{reports[i]['id']} · {reports[i]['record_reference']} · {reports[i]['created_at']}", key="xai_report_select")
        report = reports[idx]; st.code(_report_text(report), language="text")
        a,b,c = st.columns(3)
        a.download_button("Download TXT", _report_text(report).encode(), file_name=f"MATRIQ_{report['id']}.txt", mime="text/plain")
        pdf = _pdf_bytes(report)
        if pdf: b.download_button("Download PDF", pdf, file_name=f"MATRIQ_{report['id']}.pdf", mime="application/pdf")
        else: b.caption("PDF export requires reportlab: python -m pip install reportlab")
        c.download_button("Download CSV", pd.DataFrame([report]).to_csv(index=False).encode(), file_name=f"MATRIQ_{report['id']}.csv", mime="text/csv")
        edit_notes = st.text_area("Edit saved report notes", value=report.get("teacher_notes",""), key=f"xai_edit_notes_{report['id']}")
        edit_follow = st.text_area("Edit follow-up considerations", value=report.get("follow_up",""), key=f"xai_edit_follow_{report['id']}")
        if st.button("Save report edits", key=f"xai_save_edits_{report['id']}"):
            report["teacher_notes"] = edit_notes; report["follow_up"] = edit_follow
            report["last_updated"] = datetime.now().isoformat(timespec="seconds")
            st.success("Report updated. Download it again to include the edits.")
        if st.button("Delete report snapshot", key=f"xai_delete_report_{report['id']}"):
            st.session_state[REPORTS_KEY] = [r for r in reports if r["id"] != report["id"]]; st.rerun()
    callout("Privacy and research safeguards", "Use anonymized references. Do not upload identifiable student information without authorization. SHAP describes this fitted model; it does not establish causation. Feedback and report snapshots are session-based, so export them before the session ends.", "#ffbd45")
