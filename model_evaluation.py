"""MATRIQ | Model Evaluation & Optimization
A reproducible, dataset-aware evaluation workspace for supervised models.
"""
from __future__ import annotations
import time
import warnings
from html import escape
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor, ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, StratifiedKFold, KFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


class XGBoostLabelSafeClassifier(ClassifierMixin, BaseEstimator):
    """Encode string class labels for XGBoost, then return original labels."""
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(np.asarray(y).astype(str))
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_encoded)
        self.classes_ = self.label_encoder_.classes_
        if hasattr(self.estimator_, "n_features_in_"):
            self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict(self, X):
        encoded = self.estimator_.predict(X)
        return self.label_encoder_.inverse_transform(np.asarray(encoded, dtype=int))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def get_booster(self):
        return self.estimator_.get_booster()


def _callout(title, body, kind="info"):
    colors = {"info": ("#20c9df", "#10263f"), "success": ("#27d9a2", "#102d2b"), "warning": ("#ffbd45", "#302719")}
    accent, bg = colors.get(kind, colors["info"])
    st.html(f'''<div style="background:{bg};border:1px solid {accent}66;border-left:4px solid {accent};border-radius:12px;padding:14px 17px;margin:10px 0 16px;color:#d9e8f8"><div style="font-weight:700;color:{accent};margin-bottom:5px">{title}</div><div>{body}</div></div>''')


def _table(df):
    """Render compact MATRIQ-styled HTML tables instead of white Streamlit tables."""
    if df is None or df.empty:
        _callout("No table data", "There are no results to display yet.", "info")
        return
    headers = "".join(f"<th>{escape(str(col))}</th>" for col in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for value in row.tolist():
            if pd.isna(value) if not isinstance(value, (list, dict, tuple)) else False:
                shown = "—"
            elif isinstance(value, (float, np.floating)):
                shown = f"{value:.4f}" if np.isfinite(value) else "—"
            else:
                shown = str(value)
            cells.append(f"<td>{escape(shown)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown("""<style>
    .me-table-wrap{width:100%;overflow-x:auto;border:1px solid #24415f;border-radius:12px;margin:8px 0 18px;background:#0b1930}
    .me-table{width:100%;border-collapse:collapse;color:#dce9f8;font-size:0.91rem;line-height:1.45}
    .me-table th{background:#12304b;color:#62dced;text-align:left;font-weight:750;padding:12px 14px;border-bottom:1px solid #2a4b68;white-space:nowrap}
    .me-table td{padding:11px 14px;border-bottom:1px solid #1e3852;color:#d4e2f2;vertical-align:top}
    .me-table tbody tr:nth-child(even){background:#10233c}
    .me-table tbody tr:last-child td{border-bottom:0}
    </style><div class="me-table-wrap"><table class="me-table"><thead><tr>""" + headers + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>""", unsafe_allow_html=True)


def _prep_xy(df, target, features, task):
    data = df[features + [target]].copy().replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[target])
    X = data[features]
    y = data[target]
    if task == "classification":
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")
        if y.value_counts().min() < 2:
            raise ValueError("Each target class needs at least two observations for a stratified split.")
    else:
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if y.nunique() < 2:
            raise ValueError("Regression requires a numeric target with at least two distinct values.")
    numeric = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    pre = ColumnTransformer(transformers, remainder="drop")
    return X, y, pre


def _models(task, seed):
    if task == "classification":
        models = [
            ("Baseline · majority class", DummyClassifier(strategy="most_frequent")),
            ("Logistic Regression", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed)),
            ("Decision Tree", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=seed)),
            ("Random Forest", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=seed, n_jobs=-1)),
            ("Support Vector Machine", SVC(C=1.0, probability=True, class_weight="balanced", random_state=seed)),
            ("k-Nearest Neighbors", KNeighborsClassifier(n_neighbors=5)),
            ("Naive Bayes", None),
            ("Gradient Boosting", GradientBoostingClassifier(random_state=seed)),
        ]
        from sklearn.naive_bayes import GaussianNB
        models[6] = ("Naive Bayes", GaussianNB())
        if XGBOOST_AVAILABLE:
            xgb_model = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.9, colsample_bytree=.9, eval_metric="logloss", random_state=seed, n_jobs=-1)
            models.append(("XGBoost", XGBoostLabelSafeClassifier(xgb_model)))
        return models
    models = [
        ("Baseline · mean predictor", DummyRegressor(strategy="mean")),
        ("Linear Regression", LinearRegression()),
        ("Decision Tree", DecisionTreeRegressor(max_depth=5, random_state=seed)),
        ("Random Forest", RandomForestRegressor(n_estimators=250, random_state=seed, n_jobs=-1)),
        ("Support Vector Regression", SVR(C=1.0, epsilon=.1)),
        ("k-Nearest Neighbors", KNeighborsRegressor(n_neighbors=5)),
        ("Gradient Boosting", GradientBoostingRegressor(random_state=seed)),
        ("Ridge", Ridge(alpha=1.0)),
        ("Lasso", Lasso(alpha=.01, max_iter=5000)),
    ]
    if XGBOOST_AVAILABLE:
        models.append(("XGBoost", XGBRegressor(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.9, colsample_bytree=.9, objective="reg:squarederror", random_state=seed, n_jobs=-1)))
    return models


def _evaluate(task, model, pre, X_train, y_train, X_val, y_val, X_test, y_test, cv_splits, seed):
    pipe = Pipeline([("preprocess", clone(pre)), ("model", clone(model))])
    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    train_pred, val_pred, test_pred = pipe.predict(X_train), pipe.predict(X_val), pipe.predict(X_test)
    if task == "classification":
        def metrics(y, p):
            return (accuracy_score(y,p), precision_score(y,p,average="weighted",zero_division=0), recall_score(y,p,average="weighted",zero_division=0), f1_score(y,p,average="weighted",zero_division=0))
        tr, va, te = metrics(y_train,train_pred), metrics(y_val,val_pred), metrics(y_test,test_pred)
        auc = np.nan
        try:
            proba = pipe.predict_proba(X_test)
            auc = roc_auc_score(y_test, proba[:,1], multi_class="ovr", average="weighted") if proba.shape[1] == 2 else roc_auc_score(y_test,proba,multi_class="ovr",average="weighted",labels=pipe.classes_)
        except Exception:
            pass
        row = {"Model": "", "Train F1":tr[3], "Validation F1":va[3], "Test accuracy":te[0], "Test precision":te[1], "Test recall":te[2], "Test F1":te[3], "Test ROC-AUC":auc, "Fit time (s)":fit_seconds}
    else:
        def metrics(y,p): return (r2_score(y,p), mean_absolute_error(y,p), mean_squared_error(y,p)**.5)
        tr, va, te = metrics(y_train,train_pred), metrics(y_val,val_pred), metrics(y_test,test_pred)
        row = {"Model":"", "Train R²":tr[0], "Validation R²":va[0], "Test R²":te[0], "Test MAE":te[1], "Test RMSE":te[2], "Fit time (s)":fit_seconds}
    return pipe, row


def render_model_evaluation():
    st.html("""<style>
    .me-page-title{font-family:'Orbitron',sans-serif!important;color:#e7f1ff!important;font-size:clamp(1.8rem,3vw,2.55rem)!important;font-weight:700!important;letter-spacing:-.035em!important;line-height:1.25!important;margin:.2rem 0 .65rem!important}
    .me-page-description{color:#b8cbe1;font-size:1rem;line-height:1.7;max-width:900px;margin-bottom:1.2rem}
    .me-report-note{color:#d4e2f2!important;background:#0d1d33;border:1px solid #24415f;border-radius:10px;padding:12px 14px}
    </style>
    <div class="hero-label">MATRIQ RESEARCH PLATFORM · MODEL VALIDATION</div>
    <h1 class="me-page-title">Model Evaluation &amp; Optimization</h1>
    <div class="me-page-description">Compare supervised models using consistent data splits, validation metrics, test performance, and targeted optimization.</div>""")
    try:
        from dataset_manager import get_active_dataset
        df, dataset_label = get_active_dataset()
    except Exception as exc:
        _callout("Dataset unavailable", str(exc), "warning"); return
    if df.empty or len(df) < 20:
        _callout("Insufficient data", "Select a dataset with at least 20 usable observations.", "warning"); return
    st.markdown("### Active dataset")
    st.caption(f"{dataset_label} · {len(df):,} observations × {len(df.columns):,} columns")
    st.markdown("### 1 · Define the experiment")
    task = st.radio("Learning task", ["classification", "regression"], horizontal=True, format_func=lambda x: x.title(), key="me_task")
    columns = df.columns.astype(str).tolist()
    default_target = "G3" if "G3" in columns else columns[-1]
    if task == "classification" and "G3" in columns:
        threshold = st.number_input("Provisional underachievement threshold for G3", min_value=0.0, max_value=20.0, value=10.0, step=.5, key="me_g3_threshold")
        target_name = "MATRIQ_underachievement_label"
        work = df.copy()
        work[target_name] = np.where(pd.to_numeric(work["G3"], errors="coerce") < threshold, "Below threshold", "At/above threshold")
        target = target_name
        st.caption("Research safeguard: G1, G2, and G3 are excluded from classification predictors. The threshold is provisional and must be justified against the grading context; G3=0 records require separate review.")
        candidate_features = [c for c in columns if c not in {"G1", "G2", "G3"}]
        if not candidate_features: candidate_features = [c for c in columns if c != "G3"]
    else:
        work = df.copy()
        if task == "regression":
            numeric_targets = [c for c in columns if pd.api.types.is_numeric_dtype(work[c])]
            if not numeric_targets:
                _callout("No numeric target", "Regression requires a numeric target column.", "warning"); return
            target = st.selectbox("Numeric target", numeric_targets, index=numeric_targets.index(default_target) if default_target in numeric_targets else 0, key="me_reg_target")
        else:
            target = st.selectbox("Classification target", columns, index=columns.index(default_target), key="me_class_target")
            if work[target].nunique(dropna=True) > 20:
                _callout("Target may be continuous", "This column has many unique values. Consider regression or create a defensible categorical outcome first.", "warning")
        candidate_features = [c for c in columns if c != target]
        if task == "regression" and "G3" == target and "G1" in columns and "G2" in columns:
            st.caption("UCI trajectory scenario: G1 and G2 are permitted predictors here because this is a later-stage G3 prediction, not the early-identification classification scenario.")
    if len(candidate_features) < 1:
        _callout("No eligible predictors", "At least one predictor is required.", "warning"); return
    default_features = [c for c in candidate_features if not any(t in c.lower() for t in ["id", "studentid", "index"])]
    if task == "classification" and "G3" in columns:
        default_features = [c for c in candidate_features if c not in {"G1","G2","G3"}]
    selected_features = st.multiselect("Predictor variables", candidate_features, default=default_features, key="me_features", help="Exclude identifiers, post-outcome information, and variables that would cause target leakage.")
    c1,c2,c3 = st.columns(3)
    with c1: test_size = st.slider("Test proportion", .15, .35, .20, .05, key="me_test_size")
    with c2: val_size = st.slider("Validation proportion", .10, .30, .20, .05, key="me_val_size")
    with c3: seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1, key="me_seed")
    if len(selected_features) < 1:
        _callout("Select predictors", "Choose at least one predictor before running the experiment.", "warning"); return
    if test_size + val_size >= .7:
        _callout("Invalid split", "The combined validation and test proportions must leave a substantial training set.", "warning"); return
    st.markdown("### 2 · Run model comparison")
    st.caption("The data are split into training, validation, and test subsets. Models are selected using validation performance; the test subset is reserved for final comparison.")
    if st.button("Run evaluation", type="primary", key="me_run"):
        try:
            X,y,pre = _prep_xy(work, target, selected_features, task)
            stratify = y if task == "classification" else None
            X_trainval, X_test, y_trainval, y_test = train_test_split(X,y,test_size=test_size,random_state=int(seed),stratify=stratify)
            relative_val = val_size / (1-test_size)
            stratify_tv = y_trainval if task == "classification" else None
            X_train, X_val, y_train, y_val = train_test_split(X_trainval,y_trainval,test_size=relative_val,random_state=int(seed),stratify=stratify_tv)
            if task == "classification" and y_train.value_counts().min() < 2:
                raise ValueError("A class has too few training observations. Use a larger dataset or revise the split proportions.")
            records, fitted = [], {}
            for name, model in _models(task,int(seed)):
                if task == "classification" and y_train.nunique() > 2 and name == "Support Vector Machine":
                    model = SVC(C=1.0, probability=True, class_weight="balanced", random_state=int(seed), decision_function_shape="ovr")
                try:
                    pipe,row = _evaluate(task,model,pre,X_train,y_train,X_val,y_val,X_test,y_test,5,int(seed))
                    row["Model"] = name; records.append(row); fitted[name] = pipe
                except Exception as model_exc:
                    records.append({"Model":name,"Error":f"{type(model_exc).__name__}: {model_exc}"})
            results = pd.DataFrame(records)
            st.session_state["matriq_eval_results"] = results
            st.session_state["matriq_eval_models"] = fitted
            st.session_state["matriq_eval_context"] = {"task":task,"target":target,"features":selected_features,"dataset":dataset_label,"X_train":X_train,"y_train":y_train,"X_val":X_val,"y_val":y_val,"X_test":X_test,"y_test":y_test,"pre":pre,"seed":int(seed)}
        except Exception as exc:
            _callout("Evaluation could not run", f"{type(exc).__name__}: {exc}", "warning")
    results = st.session_state.get("matriq_eval_results")
    context = st.session_state.get("matriq_eval_context")
    if results is None or context is None:
        _callout("Ready to evaluate", "Configure the target and predictors, then run the experiment. The test set is held back from model selection.")
        return
    if context["dataset"] != dataset_label or context["task"] != task or context["target"] != target or context["features"] != selected_features:
        _callout("Configuration changed", "Run evaluation again to refresh results for the current dataset and settings.", "warning"); return
    st.markdown("### 3 · Comparative performance")
    _table(results.round(4))
    valid = results[results.get("Validation F1" if task == "classification" else "Validation R²", pd.Series(index=results.index,dtype=float)).notna()] if "Error" not in results.columns else results[~results["Error"].notna()]
    if not valid.empty:
        metric = "Validation F1" if task == "classification" else "Validation R²"
        best_name = valid.sort_values(metric, ascending=False).iloc[0]["Model"]
        _callout("Best validation model", f"{best_name} has the strongest {metric} among the successfully evaluated models. The test metrics are reported for comparison, but model choice should be justified primarily by validation performance.", "success")
    st.markdown("### 4 · Final test-set diagnostics")
    fitted = st.session_state.get("matriq_eval_models", {})
    if fitted:
        chosen = st.selectbox("Inspect model", list(fitted), key="me_inspect_model")
        pipe = fitted[chosen]
        X_test,y_test=context["X_test"],context["y_test"]
        pred=pipe.predict(X_test)
        if task == "classification":
            cm=confusion_matrix(y_test,pred,labels=pipe.classes_)
            plot_col, report_col = st.columns([1, 1], gap="large")
            with plot_col:
                fig,ax=plt.subplots(figsize=(3.8,3.2),dpi=110)
                fig.patch.set_facecolor("#081426"); ax.set_facecolor("#0b1b31")
                im=ax.imshow(cm,cmap="PuBu",aspect="auto")
                cbar=fig.colorbar(im,ax=ax,fraction=.046,pad=.04); cbar.ax.yaxis.set_tick_params(color="#c7d8eb")
                plt.setp(cbar.ax.get_yticklabels(),color="#c7d8eb")
                ax.set_xticks(range(len(pipe.classes_)),pipe.classes_,rotation=28,ha="right",color="#d8e7f7")
                ax.set_yticks(range(len(pipe.classes_)),pipe.classes_,color="#d8e7f7")
                ax.set_xlabel("Predicted",color="#c7d8eb",labelpad=8); ax.set_ylabel("Actual",color="#c7d8eb",labelpad=8)
                ax.set_title("Confusion matrix · held-out test set",color="#e4efff",fontsize=10,pad=12)
                ax.tick_params(colors="#c7d8eb")
                for spine in ax.spines.values(): spine.set_color("#34516e")
                threshold=cm.max()/2 if cm.size else 0
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="#071426" if cm[i,j]>threshold else "#f0f6ff",fontweight="bold",fontsize=10)
                fig.tight_layout(pad=1.0); st.pyplot(fig,use_container_width=False); plt.close(fig)
            with report_col:
                st.markdown("#### Classification report")
                report=classification_report(y_test,pred,zero_division=0,output_dict=True)
                report_df=pd.DataFrame(report).transpose().reset_index().rename(columns={"index":"Class / metric"})
                _table(report_df.round(3))
        else:
            chart_a, chart_b = st.columns(2, gap="large")
            with chart_a:
                fig,ax=plt.subplots(figsize=(5,3.6),dpi=110); fig.patch.set_facecolor("#081426"); ax.set_facecolor("#0b1b31")
                ax.scatter(y_test,pred,alpha=.75,color="#28c7dc",edgecolors="none"); lo=min(float(y_test.min()),float(np.min(pred))); hi=max(float(y_test.max()),float(np.max(pred))); ax.plot([lo,hi],[lo,hi],"--",color="#a78bfa")
                ax.set_xlabel("Actual",color="#c7d8eb"); ax.set_ylabel("Predicted",color="#c7d8eb"); ax.set_title("Actual vs predicted · held-out test set",color="#e4efff",fontsize=10)
                ax.tick_params(colors="#c7d8eb"); [sp.set_color("#34516e") for sp in ax.spines.values()]; fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
            with chart_b:
                residuals=y_test-pred
                fig,ax=plt.subplots(figsize=(5,3.6),dpi=110); fig.patch.set_facecolor("#081426"); ax.set_facecolor("#0b1b31")
                ax.scatter(pred,residuals,alpha=.75,color="#28c7dc",edgecolors="none"); ax.axhline(0,ls="--",color="#a78bfa")
                ax.set_xlabel("Predicted",color="#c7d8eb"); ax.set_ylabel("Residual",color="#c7d8eb"); ax.set_title("Residual diagnostic",color="#e4efff",fontsize=10)
                ax.tick_params(colors="#c7d8eb"); [sp.set_color("#34516e") for sp in ax.spines.values()]; fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    st.markdown("### 5 · Cross-validation and optimization")
    _callout("Validation discipline", "Cross-validation is performed on the training portion only. Hyperparameter search must not use the held-out test set.")
    model_names=list(fitted)
    if model_names:
        opt_model_name=st.selectbox("Model to optimize",model_names,key="me_opt_model")
        if st.button("Tune selected model",key="me_tune"):
            try:
                base=fitted[opt_model_name]
                param_grid={}
                model=base.named_steps["model"]
                if isinstance(model,(RandomForestClassifier,RandomForestRegressor,ExtraTreesClassifier,ExtraTreesRegressor)):
                    param_grid={"model__n_estimators":[150,250,400],"model__max_depth":[None,5,10,20],"model__min_samples_leaf":[1,2,4]}
                elif isinstance(model,(DecisionTreeClassifier,DecisionTreeRegressor)):
                    param_grid={"model__max_depth":[None,3,5,8,12],"model__min_samples_leaf":[1,2,4,8]}
                elif isinstance(model,(LogisticRegression,Ridge,Lasso)):
                    param_grid={"model__C":[.01,.1,1,10,100]} if isinstance(model,LogisticRegression) else {"model__alpha":[.001,.01,.1,1,10]}
                elif isinstance(model,(SVC,SVR)):
                    param_grid={"model__C":[.1,1,10,100],"model__gamma":["scale","auto"]}
                elif isinstance(model,(KNeighborsClassifier,KNeighborsRegressor)):
                    param_grid={"model__n_neighbors":[3,5,7,9,11],"model__weights":["uniform","distance"]}
                elif isinstance(model,(GradientBoostingClassifier,GradientBoostingRegressor)):
                    param_grid={"model__n_estimators":[100,200,300],"model__learning_rate":[.03,.05,.1],"model__max_depth":[2,3,4]}
                elif isinstance(model, XGBoostLabelSafeClassifier):
                    param_grid={"model__estimator__n_estimators":[100,200,300],"model__estimator__max_depth":[2,3,5],"model__estimator__learning_rate":[.03,.05,.1]}
                elif XGBOOST_AVAILABLE and model.__class__.__name__.startswith("XGB"):
                    param_grid={"model__n_estimators":[100,200,300],"model__max_depth":[2,3,5],"model__learning_rate":[.03,.05,.1]}
                if not param_grid: raise ValueError("No tuning grid is defined for this estimator.")
                cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=context["seed"]) if task=="classification" else KFold(n_splits=3,shuffle=True,random_state=context["seed"])
                scoring="f1_weighted" if task=="classification" else "r2"
                search=RandomizedSearchCV(base,param_grid,n_iter=min(8,np.prod([len(v) for v in param_grid.values()])),scoring=scoring,cv=cv,random_state=context["seed"],n_jobs=-1,refit=True)
                with st.spinner("Searching hyperparameters using training data only..."):
                    search.fit(context["X_train"],context["y_train"])
                st.session_state["matriq_eval_tuned"]={"name":opt_model_name,"estimator":search.best_estimator_,"params":search.best_params_,"score":search.best_score_}
            except Exception as exc:
                _callout("Optimization failed",f"{type(exc).__name__}: {exc}","warning")
        tuned=st.session_state.get("matriq_eval_tuned")
        if tuned:
            st.write(f"Optimized model: **{tuned['name']}**")
            _table(pd.DataFrame([{"Best CV score":tuned["score"],"Best parameters":str(tuned["params"])}]))
            final=tuned["estimator"].predict(context["X_test"])
            if task=="classification":
                st.write({"Optimized test accuracy":accuracy_score(context["y_test"],final),"Optimized test F1":f1_score(context["y_test"],final,average="weighted",zero_division=0)})
            else:
                st.write({"Optimized test R²":r2_score(context["y_test"],final),"Optimized test RMSE":mean_squared_error(context["y_test"],final)**.5,"Optimized test MAE":mean_absolute_error(context["y_test"],final)})
    st.markdown("### 6 · Export experiment results")
    csv=results.to_csv(index=False).encode("utf-8")
    st.download_button("Download model comparison (CSV)",csv,file_name="matriq_model_evaluation.csv",mime="text/csv")
    _callout("Interpretation and academic caution", "Performance is specific to this dataset, target definition, feature set, and split. For UCI Mathematics, the G3 threshold is provisional, G3=0 observations need investigation, and results from two Portuguese schools should not be generalized directly to another school context. Model metrics support research analysis; they do not diagnose students or replace teacher judgment.", "warning")
