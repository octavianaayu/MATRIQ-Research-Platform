from pathlib import Path
import html
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dataset_manager import get_active_dataset, render_dataset_manager

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "student-mat.csv"

CORE_FEATURES = [
    "studytime", "failures", "absences", "schoolsup", "famsup",
    "paid", "activities", "higher", "traveltime", "internet"
]
CONTEXT_FEATURES = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian",
    "nursery", "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health"
]
ALL_NON_GRADE_FEATURES = CORE_FEATURES + CONTEXT_FEATURES
SCENARIO_B_FEATURES = CORE_FEATURES + ["G1", "G2"]

VARIABLE_DESCRIPTIONS = {
    "school": "Student's school (GP or MS).", "sex": "Student's sex as recorded in the dataset.",
    "age": "Student age in years.", "address": "Home address type (urban or rural).",
    "famsize": "Family size category.", "Pstatus": "Parents' cohabitation status.",
    "Medu": "Mother's education level (ordinal code).", "Fedu": "Father's education level (ordinal code).",
    "Mjob": "Mother's job category.", "Fjob": "Father's job category.",
    "reason": "Reason for choosing the school.", "guardian": "Student's recorded guardian.",
    "traveltime": "Travel-time category from home to school.", "studytime": "Weekly study-time category.",
    "failures": "Recorded number/category of past class failures; coding requires verification.",
    "schoolsup": "Extra educational support from the school.", "famsup": "Family educational support.",
    "paid": "Paid extra classes in the subject.", "activities": "Participation in extracurricular activities.",
    "nursery": "Attendance at nursery school.", "higher": "Desire to pursue higher education.",
    "internet": "Internet access at home.", "romantic": "Recorded romantic relationship status.",
    "famrel": "Quality of family relationships (ordinal rating).", "freetime": "Free time after school (ordinal rating).",
    "goout": "Going out with friends (ordinal rating).", "Dalc": "Workday alcohol consumption rating.",
    "Walc": "Weekend alcohol consumption rating.", "health": "Current health status (ordinal rating).",
    "absences": "Number of school absences.", "G1": "First-period mathematics grade (0–20).",
    "G2": "Second-period mathematics grade (0–20).", "G3": "Final mathematics grade (0–20); used to derive the target."
}


def load_dataset():
    return get_active_dataset()[0]


def _esc(value):
    if pd.isna(value):
        return "—"
    return html.escape(str(value))


def _dark_table(data, title=None, max_height=None):
    # Render an HTML table with the MATRIQ dark theme.
    frame = data.copy()
    headers = "".join(f"<th>{_esc(col)}</th>" for col in frame.columns)
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append("<tr>" + "".join(f"<td>{_esc(v)}</td>" for v in row) + "</tr>")
    title_html = f'<div class="de-table-title">{html.escape(title)}</div>' if title else ""
    style = f'max-height:{int(max_height)}px;overflow:auto;' if max_height else ''
    st.html(f'''<div class="de-table-shell">{title_html}<div class="de-table-scroll" style="{style}">
      <table class="de-table"><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>
      </div></div>''')


def _section(title, subtitle=None):
    st.markdown(f'<div class="de-section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="de-section-subtitle">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def _cards(items, columns=4):
    cols = st.columns(columns, gap="medium")
    for i, (label, value, detail) in enumerate(items):
        with cols[i % columns]:
            st.html(f'''<div class="de-kpi-card"><div class="de-kpi-label">{html.escape(label)}</div>
              <div class="de-kpi-value">{html.escape(str(value))}</div><div class="de-kpi-detail">{html.escape(detail)}</div></div>''')


def _plot_layout(fig, height=360):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#c5d5e7"),
        margin=dict(l=24, r=24, t=55, b=30),
        title_font=dict(size=16, color="#eaf3ff"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#d8e6f5", size=12), title=dict(font=dict(color="#eaf4ff", size=12)))
    )
    fig.update_xaxes(gridcolor="rgba(123,153,184,.12)", zerolinecolor="rgba(123,153,184,.18)")
    fig.update_yaxes(gridcolor="rgba(123,153,184,.12)", zerolinecolor="rgba(123,153,184,.18)")
    return fig


def render_dataset_explorer():
    st.html('''<div class="hero-label">MATRIQ RESEARCH PLATFORM · DATA ANALYSIS</div>
      <h1 class="hero-title">Dataset Explorer &amp; EDA</h1>
      <div class="hero-description">Explore the Mathematics dataset, inspect data quality, understand variables,
      and examine the evidence informing MATRIQ's experimental design.</div>''')

    render_dataset_manager()

    try:
        df, active_label = get_active_dataset()
    except Exception as exc:
        st.error(f"Unable to load the Mathematics dataset: {exc}")
        st.caption("Expected location: data/student-mat.csv")
        return

    required = {"G1", "G2", "G3"}
    if active_label != "UCI Student Performance · Mathematics" or not required.issubset(df.columns):
        _section("Uploaded dataset overview", f"{active_label} · general-purpose inspection")
        _cards([
            ("OBSERVATIONS", f"{len(df):,}", "Rows in selected dataset"),
            ("ATTRIBUTES", f"{len(df.columns):,}", "Available columns"),
            ("MISSING CELLS", f"{int(df.isna().sum().sum()):,}", "Missing values"),
            ("DUPLICATE ROWS", f"{int(df.duplicated().sum()):,}", "Exact duplicate rows"),
        ])
        _section("Column inspection", "Review column names, data types, missingness, and distinct values.")
        audit = pd.DataFrame({"Column": df.columns, "Data type": [str(df[c].dtype) for c in df.columns], "Missing": [int(df[c].isna().sum()) for c in df.columns], "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns]})
        _dark_table(audit, "UPLOADED DATASET QUALITY CHECK")
        st.markdown("#### Data preview")
        _dark_table(df.head(20), "FIRST 20 ROWS")
        st.html('<div class="dm-callout dm-callout-info"><span class="dm-callout-mark"></span><div><strong>DATASET INTERPRETATION NOTE</strong><p>General inspection is available for uploaded data. MATRIQ does not automatically assume that similarly named columns in a user dataset follow the UCI grading definitions or provisional target convention.</p></div></div>')
        return
    missing = required.difference(df.columns)
    if missing:
        st.error(f"The dataset is missing required grade columns: {sorted(missing)}")
        return

    audit = df.copy()
    audit["Target class (provisional)"] = np.where(df["G3"] < 10, "Potential underachievement", "At or above provisional threshold")
    total = len(df)
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    zero_count = int((df.G3 == 0).sum())
    below_count = int((df.G3 < 10).sum())
    at_above_count = int((df.G3 >= 10).sum())

    st.html('''<div class="de-status-banner"><span class="de-status-dot"></span><div>
      <strong>RESEARCH STATUS · EXPLORATORY DATA AUDIT</strong><p>The G3 &lt; 10 threshold is currently provisional.
      The grading convention and the circumstances behind G3 = 0 records require verification before the target is finalised.</p>
      </div></div>''')

    tabs = st.tabs(["01 · Overview", "02 · Target audit", "03 · Variable explorer", "04 · Distributions", "05 · Relationships", "06 · Feature design"])

    with tabs[0]:
        _section("Dataset snapshot", f"{active_label} · selected dataset")
        _cards([
            ("OBSERVATIONS", f"{total:,}", "Student records"),
            ("ATTRIBUTES", f"{df.shape[1]}", "Original variables"),
            ("MISSING CELLS", f"{missing_cells:,}", "In the selected CSV"),
            ("DUPLICATE ROWS", f"{duplicate_rows:,}", "Exact duplicate records")
        ])
        _cards([
            ("G3 = 0 RECORDS", f"{zero_count}", "Require contextual investigation"),
            ("G3 BELOW 10", f"{below_count}", "Provisional class only"),
            ("G3 AT / ABOVE 10", f"{at_above_count}", "Provisional class only"),
            ("NON-GRADE CANDIDATES", f"{len(ALL_NON_GRADE_FEATURES)}", "Scenario A feature pool")
        ])
        left, right = st.columns(2, gap="large")
        with left:
            _dark_table(pd.DataFrame({"Dataset characteristic":["Source file","Subject","Observations","Attributes","Grade scale","Target source"],
              "Value":["student-mat.csv","Mathematics",total,df.shape[1],"0–20","G3 — final mathematics grade"]}), "DATASET CHARACTERISTICS")
        with right:
            _dark_table(pd.DataFrame({"Data quality check":["Missing values","Duplicate rows","G3 outside 0–20","Non-grade predictors"],
              "Result":[missing_cells,duplicate_rows,int((~df.G3.between(0,20)).sum()),len(ALL_NON_GRADE_FEATURES)]}), "DATA QUALITY SUMMARY")
        st.html('''<div class="de-insight-note"><strong>INTERPRETATION NOTE</strong><p>The dataset is an empirical resource from two Portuguese secondary schools.
        Findings from this dataset should not be treated as validation in another school's context.</p></div>''')

    with tabs[1]:
        _section("Target definition and class balance", "The current threshold is an operational choice for exploration, not yet a confirmed grading rule.")
        target = pd.DataFrame({"Provisional class":["G3 below 10","G3 at or above 10"],"Students":[below_count,at_above_count]})
        target["Share (%)"] = target.Students / total * 100
        a,b = st.columns([1.15,1], gap="large")
        with a:
            fig=px.bar(target,x="Provisional class",y="Students",color="Provisional class",text="Students",
              color_discrete_sequence=["#e6a23c","#27b9e8"],title="Class distribution under the provisional threshold")
            st.plotly_chart(_plot_layout(fig,360),use_container_width=True)
        with b:
            _dark_table(target.assign(**{"Share (%)":target["Share (%)"].map(lambda x:f"{x:.1f}%")}),"PROVISIONAL CLASS COUNTS")
            _cards([("ZERO GRADES",zero_count,f"{zero_count/total*100:.1f}% of records")],columns=1)
        st.markdown("---")
        _section("Sensitivity check for zero-grade records", "Compare the class balance if G3 = 0 records are retained or temporarily excluded.")
        zero_sensitivity=pd.DataFrame({
          "Analysis view":["Retain G3 = 0","Temporarily exclude G3 = 0"],
          "Below 10":[below_count,int(((df.G3>0)&(df.G3<10)).sum())],
          "At / above 10":[at_above_count,int((df.G3>=10).sum())],
          "Records":[total,int((df.G3>0).sum())]
        })
        zero_sensitivity["Below-10 share"]=(zero_sensitivity["Below 10"]/zero_sensitivity["Records"]*100).map(lambda x:f"{x:.1f}%")
        _dark_table(zero_sensitivity,"CLASS-BALANCE SENSITIVITY")
        st.html('''<div class="de-caution-note"><strong>WHAT WE CAN AND CANNOT CONCLUDE</strong><p>The local data dictionary does not explain why each zero final grade occurs.
        A zero may have different underlying circumstances; do not assume these records are invalid or automatically equivalent to ordinary low achievement.
        Investigate the grading convention and source documentation before final target selection.</p></div>''')
        _section("Inspect records with G3 = 0", "Rows are displayed for data auditing only; they are not student identifiers.")
        cols=[c for c in ["G1","G2","G3","absences","studytime","failures","schoolsup","famsup"] if c in df.columns]
        zeros=df.loc[df.G3==0,cols].reset_index().rename(columns={"index":"CSV row index"})
        _dark_table(zeros,"ZERO-GRADE RECORD PREVIEW")

    with tabs[2]:
        _section("Variable dictionary explorer", "Select any field to inspect its meaning, data type, unique values, and frequency profile.")
        selected=st.selectbox("Choose a variable",list(df.columns),index=list(df.columns).index("G3"))
        series=df[selected]
        st.html(f'''<div class="de-variable-panel"><div class="de-variable-name">{html.escape(selected)}</div>
          <div class="de-variable-description">{html.escape(VARIABLE_DESCRIPTIONS.get(selected,"Description not available in the local variable dictionary."))}</div></div>''')
        _cards([("DATA TYPE",str(series.dtype),"Stored representation"),("UNIQUE VALUES",series.nunique(dropna=True),"Distinct observed values"),("MISSING VALUES",int(series.isna().sum()),"Unreported entries")],columns=3)
        freq=series.value_counts(dropna=False).rename_axis("Value").reset_index(name="Frequency")
        freq["Share (%)"]=(freq.Frequency/len(series)*100).map(lambda x:f"{x:.1f}%")
        _dark_table(freq,"VALUE FREQUENCY")
        if pd.api.types.is_numeric_dtype(series):
            desc=series.describe().round(3).rename_axis("Statistic").reset_index(name="Value")
            _dark_table(desc,"DESCRIPTIVE STATISTICS")

    with tabs[3]:
        _section("Explore grade distributions", "Compare the three mathematics assessment periods on the original 0–20 scale.")
        grade=st.selectbox("Grade period",["G1","G2","G3"],index=2)
        fig=px.histogram(df,x=grade,nbins=21,color_discrete_sequence=["#27b9e8"],title=f"Distribution of {grade}")
        st.plotly_chart(_plot_layout(fig,390),use_container_width=True)
        _dark_table(df[grade].describe().round(2).rename_axis("Statistic").reset_index(name="Value"),f"{grade.upper()} SUMMARY")
        st.markdown("---")
        _section("Explore another numerical variable")
        numeric=df.select_dtypes(include=np.number).columns.tolist()
        chosen=st.selectbox("Numerical variable",numeric,index=numeric.index("absences") if "absences" in numeric else 0)
        fig2=px.histogram(df,x=chosen,marginal="box",nbins=30,color_discrete_sequence=["#9b83ff"],title=f"Distribution of {chosen}")
        st.plotly_chart(_plot_layout(fig2,390),use_container_width=True)
        categorical=df.select_dtypes(exclude=np.number).columns.tolist()
        if categorical:
            cat=st.selectbox("Categorical variable",categorical)
            counts=df[cat].value_counts().rename_axis(cat).reset_index(name="Students")
            fig3=px.bar(counts,x=cat,y="Students",color_discrete_sequence=["#25b7a6"],title=f"Frequency of {cat}")
            st.plotly_chart(_plot_layout(fig3,340),use_container_width=True)

    with tabs[4]:
        _section("Relationships among numerical variables", "Use correlations as exploratory summaries, not evidence of causation.")
        numeric_df=df.select_dtypes(include=np.number)
        corr=numeric_df.corr(numeric_only=True)
        fig=px.imshow(corr,text_auto=".2f",aspect="auto",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,
          title="Pearson correlation matrix · numeric-coded variables")
        st.plotly_chart(_plot_layout(fig,max(650,22*len(corr))),use_container_width=True)
        _section("Grade-to-grade relationships")
        grade_corr=df[["G1","G2","G3"]].corr().round(3).reset_index().rename(columns={"index":"Grade"})
        _dark_table(grade_corr,"PEARSON CORRELATION · G1, G2, G3")
        st.html('''<div class="de-caution-note"><strong>INTERPRET WITH CARE</strong><p>Pearson correlations for ordinal-coded variables are exploratory.
        They do not establish causality and may not adequately represent relationships involving categorical variables.</p></div>''')

    with tabs[5]:
        _section("MATRIQ experimental feature configurations", "Review the candidate predictor sets before model development. No model is trained in this module.")
        choice=st.radio("Choose a configuration",["A1 · Broad non-grade predictors","A2 · Educationally focused predictors","B · Performance trajectory"],horizontal=True)
        if choice.startswith("A1"):
            features=ALL_NON_GRADE_FEATURES
            description="All 30 non-grade attributes. G1 and G2 are excluded to retain an earlier-identification-oriented predictor design."
            target_text="Binary target derived provisionally from G3 (<10 versus ≥10)."
        elif choice.startswith("A2"):
            features=CORE_FEATURES
            description="Ten candidate educationally focused predictors, providing a narrower alternative to the broad non-grade feature set."
            target_text="Binary target derived provisionally from G3 (<10 versus ≥10)."
        else:
            features=SCENARIO_B_FEATURES
            description="Ten core candidate predictors plus G1 and G2. This represents a later performance-trajectory prediction setting, not the early-identification scenario."
            target_text="Continuous G3 score as the regression target."
        st.html(f'''<div class="de-feature-summary"><strong>{len(features)} PREDICTOR CANDIDATES</strong><p>{html.escape(description)}</p>
          <span>Target: {html.escape(target_text)}</span></div>''')
        feature_table=pd.DataFrame({"Feature":features,"Description":[VARIABLE_DESCRIPTIONS.get(x,"Description not available.") for x in features],
          "Data type":[str(df[x].dtype) for x in features]})
        _dark_table(feature_table,"SELECTED FEATURE CONFIGURATION")
        st.download_button("Download predictor preview (CSV)",data=df[features].to_csv(index=False).encode("utf-8"),
          file_name=f"matriq_{choice.split(' ')[0].lower()}_predictors.csv",mime="text/csv")
        st.html('''<div class="de-caution-note"><strong>DESIGN STATUS · PROVISIONAL</strong><p>Feature inclusion remains subject to checking variable timing, ethical relevance,
        and the documented coding of <code>failures</code>. This preview does not encode, scale, split, or fit the data.</p></div>''')

    st.markdown("---")
    st.caption("MATRIQ research note: this module describes the selected dataset. Patterns and correlations do not establish causal relationships or validate generalisation to other schools or education systems.")
