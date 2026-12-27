"""The Cricket Decoded — responsive, source-transparent T20I analytics dashboard."""
from html import escape
import os

# Keep hosted CPU inference bounded; never train models on app startup.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import streamlit as st

from config import ROOT, TARGET, TEAM_A, TEAM_B, VENUE
from dashboard_data import load_dashboard_data, load_scenario_model
from features import LABELS

BLUE, GOLD, TEAL, RED, NAVY = "#245DD8", "#D79A28", "#168B78", "#C95066", "#13243C"
MODEL_COLORS = {"Logistic Regression": "#168B78", "Random Forest": "#D79A28",
                "XGBoost": "#245DD8", "Elo baseline": "#8795AD"}

st.set_page_config(page_title="The Cricket Decoded | T20I Predictor", layout="wide", page_icon="🏏")
st.markdown(f"<style>{(ROOT / 'assets/dashboard.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_dashboard():
    return load_dashboard_data()

@st.cache_resource(show_spinner=False)
def cached_model(report):
    return load_scenario_model(report)

@st.cache_data(show_spinner=False, max_entries=64)
def cached_prediction(a, b, ground, _data, data_hash, model_hash):
    from predict import prediction
    report = _data["report"]
    model = cached_model(report)
    return prediction({"model":model,"report":report},_data["matches"],a,b,ground)

def chart(fig, height=330):
    fig.update_layout(height=height, font=dict(family="Arial, sans-serif", color=NAVY, size=12),
                      paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      margin=dict(l=12, r=18, t=24, b=38),
                      legend=dict(orientation="h", y=1.06, x=0, title_text=""),
                      hoverlabel=dict(bgcolor="white", font_color=NAVY))
    fig.update_xaxes(gridcolor="#E5EBF4", zerolinecolor="#A9B7CC", automargin=True)
    fig.update_yaxes(gridcolor="#E5EBF4", zerolinecolor="#A9B7CC", automargin=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


try:
    bundle = cached_dashboard()
    matches = bundle["matches"]
except Exception as exc:
    st.title("The Cricket Decoded")
    st.warning("No valid trained model is available. No forecast is shown.")
    st.code("python -m pip install -r requirements-training.txt\npython train_model.py\npython -m streamlit run app.py", language="bash")
    st.caption(str(exc))
    st.stop()

report = bundle["report"]
metrics = bundle["metrics"]
teams = sorted(set(matches.team_a) | set(matches.team_b))
st.sidebar.title("Match predictor")
st.sidebar.caption("Choose a pre-match scenario")
a = st.sidebar.selectbox("Team A", teams, index=teams.index(TEAM_A) if TEAM_A in teams else 0)
options = [t for t in teams if t != a]
b = st.sidebar.selectbox("Team B", options, index=options.index(TEAM_B) if TEAM_B in options else 0)
grounds = sorted(set(matches.venue) | {VENUE})
ground = st.sidebar.selectbox("Venue", grounds, index=grounds.index(VENUE))
st.sidebar.divider()
st.sidebar.markdown("**Prediction date**")
st.sidebar.caption(TARGET.strftime("%d %B %Y") + " · Pre-match only")
st.sidebar.markdown("**Data coverage**")
st.sidebar.caption(f"{report['match_count']:,} decisive men's T20Is · through {report['max_date']}")
st.sidebar.caption("No toss, lineup, pitch or weather inputs.")
default = (a, b, ground) == (TEAM_A, TEAM_B, VENUE)
try:
    if default:
        # Show the actual previously computed forecast immediately.
        result = bundle["forecast"]
    else:
        with st.spinner("Calculating the selected match scenario…"):
            result = cached_prediction(a,b,ground,bundle,report["data_sha256"],report.get("native_model_sha256", report["selected_model"]))
except Exception as exc:
    st.error(f"Unable to calculate the requested scenario: {exc}")
    st.stop()
date_label = TARGET.strftime("%d %B %Y")
subtitle = f"3rd men's T20I · {date_label} · Maharashtra Cricket Association Stadium, Pune" if default else f"Men's T20I scenario · {date_label} · {escape(ground)}"
st.markdown(f'<div class="hero"><div class="brand">The Cricket Decoded / Match prediction</div><h1>{escape(a)} vs {escape(b)}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)
if default:
    st.caption("[Official BCCI fixture](https://www.bcci.tv/matches/a22a8c66-5014-4f14-9ce8-dd38bb7f6c5a/More/news?category=bcci-news)")
p = result["probability_a"]
q = result["probability_b"]
st.markdown(f"""
<div class="score-grid">
  <div class="score-team a"><div class="team">{escape(a)}</div><div class="p">{p:.2%}</div><div class="sub">Estimated win probability</div></div>
  <div class="score-team b"><div class="team">{escape(b)}</div><div class="p">{q:.2%}</div><div class="sub">Estimated win probability</div></div>
</div>
<div class="probbar" role="img" aria-label="{escape(a)} {p:.2%}, {escape(b)} {q:.2%}"><div class="first" style="width:{p*100:.6f}%"></div><div class="second" style="width:{q*100:.6f}%"></div></div>
<div class="bar-label"><span>{escape(a)}</span><span>{escape(b)}</span></div>
""", unsafe_allow_html=True)
selected = metrics[(metrics.model == report["selected_model"]) & (metrics.split == "test")].iloc[0]
c1,c2,c3,c4 = st.columns(4)
c1.metric("Selected model", report["selected_model"])
c2.metric("Held-out accuracy", f"{selected.accuracy:.2%}")
c3.metric("Historical matches", f"{report['match_count']:,}")
c4.metric("Elo win probability · Team A", f"{result['elo_probability_a']:.2%}")
st.caption("Win probabilities are conditional on a decisive result. Held-out accuracy describes the frozen test model, not a guarantee for this fixture.")
if report["warnings"]:
    with st.expander("Data coverage & forecast limitations", expanded=False):
        for warning in report["warnings"]:
            st.warning(warning)
        st.write("Actual sources are documented in the Data & methodology tab; ESPNcricinfo was not accessible for the supplied dataset.")

section = st.radio("Dashboard section", ["Team form", "Prediction drivers", "Model performance", "Data & methodology"], horizontal=True, label_visibility="collapsed")
if section == "Team form":
    st.subheader("Team strengths")
    c1,c2,c3 = st.columns(3)
    c1.metric(f"{a} Elo", f"{result['team_a_elo']:.1f}")
    c2.metric(f"{b} Elo", f"{result['team_b_elo']:.1f}")
    c3.metric("Head-to-head sample", int(result["features"]["h2h_sample"]))
    st.subheader("Recent form")
    cols=st.columns(2)
    for t, col in zip([a,b], cols):
        with col:
            with st.container(border=True):
                hist=matches[(matches.team_a==t)|(matches.team_b==t)].tail(10).copy()
                hist["Result"]=hist.winner.map(lambda w:"W" if w==t else "L")
                hist["Opponent"]=hist.apply(lambda r:r.team_b if r.team_a==t else r.team_a,axis=1)
                st.markdown(f"**{t}**")
                st.caption(f"{(hist.Result=='W').sum()} wins in {len(hist)} decisive matches · oldest to latest")
                pills="".join(f'<span class="form-pill form-{"win" if v=="W" else "loss"}">{v}</span>' for v in hist.Result)
                st.markdown(f'<div class="form-strip">{pills}</div>',unsafe_allow_html=True)
                st.dataframe(hist[["date","Opponent","venue","Result"]].rename(columns={"date":"Date","venue":"Venue"}).iloc[::-1],hide_index=True,width="stretch")
    pair = matches[((matches.team_a==a)&(matches.team_b==b))|((matches.team_a==b)&(matches.team_b==a))].tail(10)
    st.subheader("Head-to-head & venue")
    c1,c2,c3=st.columns(3)
    c1.metric(f"{a} H2H wins", int((pair.winner==a).sum()))
    c2.metric(f"{b} H2H wins", int((pair.winner==b).sum()))
    c3.metric("H2H fixtures", len(pair))
    st.caption(f"Venue sample: {a} {result['venue_a_matches']} matches; {b} {result['venue_b_matches']} matches. Small samples are shrunk toward 50%.")

if section == "Prediction drivers":
    import plotly.express as px
    st.subheader("What moves the prediction?")
    details=pd.DataFrame(result["explanations"])
    details["feature"]=details.feature.map(LABELS)
    details=details.sort_values("probability_change_pp")
    details["direction"]=details.probability_change_pp.map(lambda v:f"Supports {a}" if v>=0 else f"Supports {b}")
    fig=px.bar(details,x="probability_change_pp",y="feature",orientation="h",color="direction",
               color_discrete_map={f"Supports {a}":BLUE,f"Supports {b}":GOLD},
               labels={"probability_change_pp":f"Effect on {a} probability (percentage points)","feature":"","direction":""})
    fig.update_traces(marker_line_width=0)
    chart(fig,390)
    st.caption("One feature at a time, compared with its neutral value. Effects are neither additive nor causal; not SHAP.")
    st.subheader("Global feature importance")
    importance=bundle["importance"].copy().sort_values("log_loss_increase")
    importance["feature"]=importance.feature.map(LABELS)
    chart(px.bar(importance,x="log_loss_increase",y="feature",orientation="h",error_x="std",
                 color_discrete_sequence=[TEAL],labels={"log_loss_increase":"Increase in held-out log loss","feature":""}),410)
    st.caption("Permutation importance on the frozen test period. Negative values are possible.")
    with st.expander("Raw pre-match features"):
        st.dataframe(pd.DataFrame({"Feature":[LABELS[k] for k in result["features"]],"Value":list(result["features"].values())}),hide_index=True,width="stretch")

if section == "Model performance":
    import plotly.express as px
    st.subheader("Chronological backtest")
    st.caption("2022 warm-up → 2023–2025 training → Jan–Jun 2026 validation → Jul–26 Dec 2026 test")
    test_metrics=metrics[metrics.split=="test"].copy()
    validation_metrics=metrics[metrics.split=="validation"].copy()
    c1,c2=st.columns(2)
    with c1:
        st.markdown("**Test accuracy**")
        fig=px.bar(test_metrics,x="accuracy",y="model",orientation="h",color="model",color_discrete_map=MODEL_COLORS,
                   labels={"accuracy":"Accuracy","model":""},text_auto=".1%")
        fig.update_layout(showlegend=False)
        fig.update_xaxes(tickformat=".0%",range=[0,1])
        chart(fig,290)
    with c2:
        st.markdown("**Validation log loss · lower is better**")
        fig=px.bar(validation_metrics,x="log_loss",y="model",orientation="h",color="model",
                   color_discrete_map=MODEL_COLORS,labels={"log_loss":"Log loss","model":""},text_auto=".3f")
        fig.update_layout(showlegend=False)
        fig.update_xaxes(rangemode="tozero")
        chart(fig,290)
    st.dataframe(metrics.round(4),hide_index=True,width="stretch")
    st.caption("Selection uses minimum validation log loss among ML candidates. The held-out test estimators were frozen; the final forecast model was refitted after evaluation.")
    st.subheader("Calibration")
    test=bundle["test_predictions"].copy()
    test["bin"]=pd.cut(test.probability_a,bins=[0,.2,.4,.6,.8,1],include_lowest=True)
    cal=test.groupby("bin",observed=True).agg(predicted=("probability_a","mean"),observed=("target","mean"),n=("target","size")).reset_index(drop=True)
    fig=px.scatter(cal,x="predicted",y="observed",size="n",range_x=[0,1],range_y=[0,1],color_discrete_sequence=[BLUE],
                   labels={"predicted":"Mean predicted probability","observed":"Observed win frequency"})
    fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line={"dash":"dash","color":"#7A8DA9"})
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    chart(fig,350)
    st.caption("Marker size represents number of held-out matches in a probability bin.")
    st.download_button("Download evaluation CSV",metrics.to_csv(index=False),"metrics.csv","text/csv")

if section == "Data & methodology":
    import plotly.express as px
    st.subheader("Dataset coverage")
    by_year=matches.assign(year=matches.date.map(lambda x:str(x.year))).copy()
    by_year["Provider"]=by_year.source.map(lambda s:"Cricbuzz" if "cricbuzz.com" in s else "BCCI" if "bcci.tv" in s else "Cricsheet" if s=="Cricsheet" else "Other")
    source_counts=by_year.groupby("Provider").size()
    cols=st.columns(max(1,len(source_counts)))
    for col,(provider,n) in zip(cols,source_counts.items()):
        col.metric(provider,f"{n:,}")
    counts=by_year.groupby(["year","Provider"]).size().reset_index(name="Matches")
    chart(px.bar(counts,x="year",y="Matches",color="Provider",barmode="stack",color_discrete_map={"Cricsheet":BLUE,"Cricbuzz":GOLD,"BCCI":TEAL},labels={"year":"Year"}),330)
    st.dataframe(matches.tail(25),hide_index=True,width="stretch")
    st.download_button("Download cleaned matches CSV",matches.to_csv(index=False),"matches.csv","text/csv")
    st.subheader("Methodology")
    st.markdown("Same-day batch Elo (K=32), last 5/10 decisive-match form, head-to-head, venue form, experience and capped rest days. Features use strictly earlier dates; team orientation is augmented and predictions symmetrized.")
    st.markdown("**Limitations:** results-only dataset; no toss, player form, score, home-country flag, pitch or weather. Venue labels are city-level where applicable. Source coverage may be incomplete.")
    with st.expander("Source URLs and training report"):
        st.json(report)
