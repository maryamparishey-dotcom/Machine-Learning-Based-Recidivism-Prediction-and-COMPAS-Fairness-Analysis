"""COMPAS Recidivism AI Lab - Streamlit app.   Run:  streamlit run streamlit_app.py"""
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_utils import CHARGE_GROUPS, MODEL_DIR, RACES, load_clean, risk_level

st.set_page_config(page_title="COMPAS Recidivism AI Lab", page_icon="⚖️", layout="wide")


@st.cache_data
def get_data():
    return load_clean()


@st.cache_resource
def get_models():
    return {p.stem: joblib.load(p) for p in MODEL_DIR.glob("*.joblib")}


@st.cache_data
def get_report():
    return json.load(open(MODEL_DIR / "report.json"))


@st.cache_data
def get_test():
    return pd.read_csv(MODEL_DIR / "test_predictions.csv")


if not (MODEL_DIR / "report.json").exists():
    st.error("Models not found. Run `python train_models.py` first.")
    st.stop()

df, models, rep, test = get_data(), get_models(), get_report(), get_test()
R = rep["report"]

st.sidebar.title("⚖️ COMPAS AI Lab")
page = st.sidebar.radio("Go to", ["🔮 Predict", "📊 Data explorer", "🧪 Model performance", "🔍 Fairness audit", "ℹ️ About"])
st.sidebar.caption("Educational project using the ProPublica COMPAS data (Broward County, FL, 2013–14). "
                   "Not for real legal or risk decisions.")


def gauge(value, title, lo=0, hi=100, suffix="%", steps=None):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title}, number={"suffix": suffix},
                                 gauge={"axis": {"range": [lo, hi]}, "bar": {"color": "#2b2d42"},
                                        "steps": steps or [{"range": [lo, hi * .33], "color": "#b7e4c7"},
                                                           {"range": [hi * .33, hi * .66], "color": "#ffe8a3"},
                                                           {"range": [hi * .66, hi], "color": "#f4a6a6"}]}))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ------------------------------------------------------------------ PREDICT
if page == "🔮 Predict":
    st.title("🔮 Predict for a person")
    st.write("Enter a profile. Four models predict different things. **Race is not used as an input** (see Fairness audit).")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", 18, 80, 28)
        sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
        priors = st.number_input("Prior convictions", 0, 40, 2)
    with c2:
        jf = st.number_input("Juvenile felonies", 0, 10, 0)
        jm = st.number_input("Juvenile misdemeanours", 0, 10, 0)
        jo = st.number_input("Other juvenile offences", 0, 10, 0)
    with c3:
        deg = st.radio("Current charge degree", ["Felony", "Misdemeanor"], horizontal=True)
        grp = st.selectbox("Current charge type", CHARGE_GROUPS, index=2)

    x = pd.DataFrame([{"age": age, "sex": sex, "priors_count": priors, "juv_fel_count": jf, "juv_misd_count": jm,
                       "juv_other_count": jo, "charge_degree": deg, "charge_group": grp}])

    def clf_prob(k):
        m = models[k]
        return float(m["model"].predict_proba(x[m["features"]])[0, 1]), m["threshold"]

    p_rec, t_rec = clf_prob("recid")
    p_vio, t_vio = clf_prob("violent")
    dec = float(np.clip(models["decile"]["model"].predict(x[models["decile"]["features"]])[0], 1, 10))
    lvl = models["risk_level"]["model"].predict(x[models["risk_level"]["features"]])[0]
    lvl_p = dict(zip(models["risk_level"]["model"].classes_, models["risk_level"]["model"].predict_proba(x[models["risk_level"]["features"]])[0]))

    a, b = st.columns(2)
    a.plotly_chart(gauge(p_rec * 100, "1) Re-offend within 2 years"), width="stretch")
    a.markdown(f"Model verdict: **{'Higher risk' if p_rec >= t_rec else 'Lower risk'}** (cut-off {t_rec:.0%}; population average {rep['report']['recid']['base_rate']:.0%})")
    b.plotly_chart(gauge(p_vio * 100, "2) Violent re-offence within 2 years", 0, 40), width="stretch")
    b.markdown(f"Model verdict: **{'Higher risk' if p_vio >= t_vio else 'Lower risk'}** (cut-off {t_vio:.0%}; population average {rep['report']['violent']['base_rate']:.0%})")
    c, d = st.columns(2)
    c.plotly_chart(gauge(dec, "3) Predicted COMPAS decile score", 1, 10, "", None), width="stretch")
    d.subheader(f"4) Predicted COMPAS category: {lvl}")
    d.plotly_chart(px.bar(x=list(lvl_p.keys()), y=list(lvl_p.values()), labels={"x": "", "y": "probability"},
                          category_orders={"x": ["Low", "Medium", "High"]}, height=220), width="stretch")

    st.subheader("What drives the model?")
    imp = rep["importances"]["recid"]
    st.plotly_chart(px.bar(x=list(imp.values()), y=list(imp.keys()), orientation="h",
                           labels={"x": "importance (drop in AUC when shuffled)", "y": ""}, height=300).update_yaxes(autorange="reversed"),
                    width="stretch")

    st.subheader("What-if: how does risk change with age and priors?")
    grid = pd.DataFrame([{**x.iloc[0].to_dict(), "age": a_, "priors_count": p_} for a_ in range(18, 71, 4) for p_ in range(0, 11)])
    m = models["recid"]
    grid["prob"] = m["model"].predict_proba(grid[m["features"]])[:, 1]
    st.plotly_chart(px.density_heatmap(grid, x="age", y="priors_count", z="prob", histfunc="avg", color_continuous_scale="RdYlGn_r",
                                       labels={"prob": "P(re-offend)"}, nbinsx=14, nbinsy=11), width="stretch")

# ------------------------------------------------------------------ EXPLORER
elif page == "📊 Data explorer":
    st.title("📊 Data explorer")
    k = st.columns(4)
    k[0].metric("People", f"{len(df):,}")
    k[1].metric("Re-offended ≤2y", f"{df.recid_2y.mean():.1%}")
    k[2].metric("Violent re-offence ≤2y", f"{df.violent_2y.mean():.1%}")
    k[3].metric("Avg COMPAS decile", f"{df.decile_score.mean():.2f}")
    f1, f2 = st.columns(2)
    races = f1.multiselect("Race", RACES, default=RACES[:3])
    ages = f2.slider("Age range", 18, 90, (18, 90))
    v = df[df.race.isin(races) & df.age.between(*ages)]
    t1, t2, t3, t4 = st.tabs(["Risk scores", "Outcomes", "Charges", "Raw data"])
    with t1:
        st.plotly_chart(px.histogram(v, x="decile_score", color="race", barmode="group", nbins=10, title="COMPAS decile score by race"), width="stretch")
        st.plotly_chart(px.box(v, x="race", y="age", color="sex", title="Age by race & sex"), width="stretch")
    with t2:
        g = v.groupby("race")[["recid_2y", "violent_2y"]].mean().reset_index().melt("race")
        st.plotly_chart(px.bar(g, x="race", y="value", color="variable", barmode="group", title="Actual 2-year re-offence rates", labels={"value": "rate"}), width="stretch")
        g2 = v.groupby("priors_count").recid_2y.mean().reset_index()
        st.plotly_chart(px.line(g2[g2.priors_count <= 25], x="priors_count", y="recid_2y", markers=True, title="Re-offence rate vs number of priors"), width="stretch")
    with t3:
        g = v.groupby("charge_group").agg(n=("recid_2y", "size"), recid=("recid_2y", "mean")).reset_index()
        st.plotly_chart(px.bar(g, x="charge_group", y="recid", hover_data="n", title="Re-offence rate by current charge type"), width="stretch")
    with t4:
        st.dataframe(v.head(1000), width="stretch")
        st.download_button("Download filtered CSV", v.to_csv(index=False), "compas_filtered.csv")

# ------------------------------------------------------------------ PERFORMANCE
elif page == "🧪 Model performance":
    st.title("🧪 Model performance")
    st.caption(f"Trained on {rep['n_train']:,} people, evaluated on {rep['n_test']:,} unseen people.")
    rows = []
    for k, label in [("recid", "Re-offend ≤2y"), ("violent", "Violent re-offence ≤2y")]:
        r = R[k]
        rows.append({"Task": label, "Model": r["best_model"], "AUC": r["auc"], "Accuracy": r["accuracy"], "F1": r["f1"]})
    st.dataframe(pd.DataFrame(rows).style.format({"AUC": "{:.3f}", "Accuracy": "{:.1%}", "F1": "{:.2f}"}), hide_index=True)
    r = R["risk_level"]; d = R["decile"]
    st.write(f"**COMPAS category (Low/Med/High)**: {r['best_model']} – accuracy {r['accuracy']:.1%}, macro-F1 {r['f1_macro']:.2f}  \n"
             f"**COMPAS decile (1–10)**: {d['best_model']} – R² {d['r2']:.2f}, mean error ±{d['mae']:.2f} points")
    cb = R["compas_baseline"]
    st.info(f"For reference, COMPAS's own score predicts 2-year re-offence with AUC {cb['recid_auc']:.3f} (our model: {R['recid']['auc']:.3f}) "
            f"and violent re-offence with AUC {cb['violent_auc']:.3f} (our model: {R['violent']['auc']:.3f}). "
            "Both are only moderately accurate: recidivism is hard to predict from this data.")
    from sklearn.metrics import roc_curve, confusion_matrix
    t = st.selectbox("Task", ["recid", "violent"], format_func=lambda s: {"recid": "Re-offend ≤2y", "violent": "Violent ≤2y"}[s])
    y = test["recid_2y" if t == "recid" else "violent_2y"]
    fig = go.Figure()
    for name, sc in [("Our model", test[f"{t}_prob"]), ("COMPAS decile", test["decile_score" if t == "recid" else "v_decile_score"])]:
        fpr, tpr, _ = roc_curve(y, sc); fig.add_scatter(x=fpr, y=tpr, name=name)
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot"), name="Chance")
    fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    c1, c2 = st.columns(2)
    c1.plotly_chart(fig, width="stretch")
    cm = confusion_matrix(y, test[f"{t}_pred"])
    c2.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred: no", "Pred: yes"], y=["Actual: no", "Actual: yes"], color_continuous_scale="Blues", title="Confusion matrix"), width="stretch")
    st.subheader("Feature importance")
    imp = rep["importances"][t]
    st.plotly_chart(px.bar(x=list(imp.values()), y=list(imp.keys()), orientation="h").update_yaxes(autorange="reversed"), width="stretch")

# ------------------------------------------------------------------ FAIRNESS
elif page == "🔍 Fairness audit":
    st.title("🔍 Fairness audit by race")
    st.write("Compares **COMPAS** (decile ≥ 5 = flagged), **our model without race**, and **our model with race** on unseen people.")
    task = st.radio("Outcome", ["Re-offend ≤2y", "Violent ≤2y"], horizontal=True)
    k = "recid" if task.startswith("Re") else "violent"
    ycol = "recid_2y" if k == "recid" else "violent_2y"
    systems = {"COMPAS": "compas_pred" if k == "recid" else "compas_violent_pred", "Our model (no race)": f"{k}_pred", "Our model (with race)": f"{k}_race_pred"}
    rows = []
    for race, g in test.groupby("race"):
        if len(g) < 40: continue
        for s, c in systems.items():
            y, p = g[ycol], g[c]
            tn, fp = ((p == 0) & (y == 0)).sum(), ((p == 1) & (y == 0)).sum()
            fn, tp = ((p == 0) & (y == 1)).sum(), ((p == 1) & (y == 1)).sum()
            rows.append({"Race": race, "System": s, "n": len(g), "False positive rate": fp / max(fp + tn, 1),
                         "False negative rate": fn / max(fn + tp, 1), "Precision (PPV)": tp / max(tp + fp, 1), "Flagged high-risk": p.mean()})
    a = pd.DataFrame(rows)
    metric = st.selectbox("Metric", ["False positive rate", "False negative rate", "Precision (PPV)", "Flagged high-risk"])
    st.plotly_chart(px.bar(a, x="Race", y=metric, color="System", barmode="group", title=metric + " by race"), width="stretch")
    st.dataframe(a.style.format({c: "{:.1%}" for c in a.columns[3:]}), hide_index=True, width="stretch")
    st.markdown("""**How to read this**
- **False positive rate** = people flagged high-risk who did *not* re-offend. ProPublica's finding: this was much higher for Black defendants.
- **Precision** = of those flagged, how many really re-offended. Northpointe (COMPAS's maker) argued this was similar across races.
- Both claims can be true at once: when base rates differ between groups, these fairness definitions can't all be satisfied together.""")
    st.subheader("Average COMPAS decile vs actual re-offence rate")
    g = test.groupby("race").agg(avg_decile=("decile_score", "mean"), actual_rate=(ycol, "mean"), n=(ycol, "size")).reset_index()
    st.dataframe(g.style.format({"avg_decile": "{:.2f}", "actual_rate": "{:.1%}"}), hide_index=True)

# ------------------------------------------------------------------ ABOUT
else:
    st.title("ℹ️ About")
    st.markdown("""
**Data:** ProPublica COMPAS analysis (`cox-violent-parsed_filt.csv`) – 10.5k defendants screened in Broward County, Florida, 2013–14.

**Four predictions**
1. Re-offence within 2 years (classification)
2. Violent re-offence within 2 years (classification)
3. COMPAS risk category Low / Medium / High (multi-class)
4. COMPAS decile score 1–10 (regression)

**Pipeline:** cleaning → feature engineering (charge type grouping) → Logistic Regression (Ridge Regression for the decile score) → threshold tuned on training data → evaluation on 25% held-out people.

**Caveats:** Recidivism = *re-arrest*, which reflects policing patterns as well as behaviour. Models are only moderately accurate and must never be used to make real decisions about people.
""")
