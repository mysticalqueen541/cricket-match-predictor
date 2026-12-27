"""The Cricket Decoded — match-first T20I preview."""
from html import escape
from io import BytesIO
import os
from zipfile import ZipFile
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import streamlit as st
from config import ROOT, TARGET, TEAM_A, TEAM_B, VENUE
from dashboard_data import load_dashboard_data, load_scenario_model
from match_visuals import cards, match_stats, wins

BLUE, GOLD, NAVY = "#245DD8", "#D79A28", "#13243C"
st.set_page_config(page_title="The Cricket Decoded | T20I Predictor",layout="wide",page_icon="🏏")
st.markdown(f"<style>{(ROOT/'assets/dashboard.css').read_text(encoding='utf-8')}</style>",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_dashboard():
    return load_dashboard_data()

@st.cache_resource(show_spinner=False)
def cached_model(report):
    return load_scenario_model(report)

@st.cache_data(show_spinner=False,max_entries=64)
def cached_prediction(a,b,ground,_data,data_hash,model_hash):
    from predict import prediction
    return prediction({"model":cached_model(_data["report"]),"report":_data["report"]},_data["matches"],a,b,ground)

@st.cache_data(show_spinner=False,max_entries=32)
def share_cards(_matches,result,default,data_hash):
    return cards(_matches,result,default)

try:
    bundle=cached_dashboard()
except Exception as exc:
    st.error(f"Unable to open the saved match data: {exc}")
    st.stop()
matches,report=bundle["matches"],bundle["report"]
teams=sorted(set(matches.team_a)|set(matches.team_b))
with st.sidebar:
    st.title("Match predictor")
    st.caption("Today's match is selected by default.")
    a=st.selectbox("Team A",teams,index=teams.index(TEAM_A))
    options=[t for t in teams if t!=a]
    b=st.selectbox("Team B",options,index=options.index(TEAM_B) if TEAM_B in options else 0)
    grounds=sorted(set(matches.venue)|{VENUE})
    ground=st.selectbox("Venue",grounds,index=grounds.index(VENUE))
    st.caption("Other selections are hypothetical match-ups, not scheduled fixtures.")
default=(a,b,ground)==(TEAM_A,TEAM_B,VENUE)
try:
    if default:
        result=bundle["forecast"]
    else:
        with st.spinner("Calculating match prediction…"):
            result=cached_prediction(a,b,ground,bundle,report["data_sha256"],report.get("native_model_sha256",report["selected_model"]))
except Exception as exc:
    st.error(f"Cannot calculate this match-up: {exc}")
    st.stop()
subtitle=f"3rd men's T20I · {TARGET:%d %B %Y} · Pune" if default else f"Hypothetical match-up · {TARGET:%d %B %Y} · {escape(ground)}"
st.markdown(f'<div class="hero"><div class="brand">The Cricket Decoded</div><h1>{escape(a)} vs {escape(b)}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)
section=st.radio("Page",["Match prediction","Match stats","How it works"],horizontal=True,label_visibility="collapsed")
hist,pair,venue=match_stats(matches,a,b,ground)
recent={t:hist[t].tail(10) for t in (a,b)}
h2h=pair.tail(10); p=result["probability_a"]; q=1-p

def comparison(title,rows):
    st.markdown(f"**{title}**")
    import plotly.graph_objects as go
    values=[]; labels=[]
    for t in (a,b):
        n=len(rows[t]); w=wins(rows[t],t)
        values.append(100*w/n if n else 0)
        labels.append(f"{w}/{n} wins" if n else "No data")
    fig=go.Figure(go.Bar(x=values,y=[a,b],orientation="h",marker_color=[BLUE,GOLD],text=labels,textposition="auto",hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.update_layout(height=180,margin=dict(l=12,r=25,t=8,b=20),paper_bgcolor="white",plot_bgcolor="white",font=dict(color=NAVY,size=14),showlegend=False)
    fig.update_xaxes(range=[0,100],ticksuffix="%",gridcolor="#E5EBF4")
    fig.update_yaxes(autorange="reversed",automargin=True)
    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})

def form_strip(t,rows):
    st.markdown(f"**{t} — {wins(rows,t)}/{len(rows)} wins**")
    pills="".join(f'<span class="form-pill form-{"win" if r.winner==t else "loss"}">{"W" if r.winner==t else "L"}</span>' for r in rows.itertuples())
    st.markdown(f'<div class="form-strip">{pills}</div>',unsafe_allow_html=True)

if section=="Match prediction":
    pick=a if p>q else b if q>p else "No clear favourite"
    st.subheader(f"Winner pick: {pick}")
    st.markdown(f'<div class="score-grid"><div class="score-team a"><div class="team">{escape(a)}</div><div class="p">{p:.2%}</div><div class="sub">Chance of winning</div></div><div class="score-team b"><div class="team">{escape(b)}</div><div class="p">{q:.2%}</div><div class="sub">Chance of winning</div></div></div><div class="probbar"><div class="first" style="width:{p*100}%"></div><div class="second" style="width:{q*100}%"></div></div>',unsafe_allow_html=True)
    st.caption("Pre-match estimate, assuming a winner. Not a guarantee.")
    st.subheader("What the numbers say")
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            comparison("Recent form · last 10 matches",recent)
            st.caption("Only matches with a winner.")
    with c2:
        with st.container(border=True):
            comparison("Head-to-head · last 10 meetings",{a:h2h,b:h2h})
            st.caption(f"{len(h2h)} meetings available in this dataset.")
    if default:
        st.info("India has the stronger recent form and head-to-head record in this dataset. Pune has very few relevant matches, so treat the venue record cautiously.")
    st.subheader("Instagram post — ready to download")
    st.caption("One match prediction and two supporting cricket stats. Each card is 1080 × 1350 px.")
    try:
        visuals=share_cards(matches,result,default,report["data_sha256"])
        for col,(name,png) in zip(st.columns(3),visuals):
            with col:
                st.image(png,width="stretch")
                st.download_button("Download PNG",png,file_name=name,mime="image/png",key=name,width="stretch")
        buf=BytesIO()
        with ZipFile(buf,"w") as z:
            for name,png in visuals: z.writestr(name,png)
        st.download_button("Download all 3 cards",buf.getvalue(),"cricket-decoded-cards.zip","application/zip")
    except Exception as exc:
        st.warning(f"Social images could not be generated: {exc}")

elif section=="Match stats":
    st.subheader("Team form")
    for col,t in zip(st.columns(2),(a,b)):
        with col:
            with st.container(border=True):
                form_strip(t,recent[t])
                st.caption("Oldest → latest | W = win, L = loss")
                rows=recent[t].copy()
                rows["Opponent"]=rows.apply(lambda r:r.team_b if r.team_a==t else r.team_a,axis=1)
                rows["Result"]=rows.winner.map(lambda w:"Won" if w==t else "Lost")
                st.dataframe(rows[["date","Opponent","Result"]].iloc[::-1].rename(columns={"date":"Date"}),hide_index=True,width="stretch")
    st.subheader("Since 2022")
    c1,c2=st.columns(2)
    with c1:
        with st.container(border=True):
            comparison("All recorded results",hist)
    with c2:
        with st.container(border=True):
            comparison("All head-to-head results",{a:pair,b:pair})
    st.subheader(f"At {ground}")
    for col,t in zip(st.columns(2),(a,b)):
        with col:
            st.metric(t,f"{wins(venue[t],t)} wins / {len(venue[t])} matches")
    st.caption("Venue records are based on matches in the dataset only. Small samples tell us very little.")
    with st.expander("See head-to-head results"):
        st.dataframe(pair[["date","winner","venue"]].iloc[::-1].rename(columns={"date":"Date","winner":"Winner","venue":"Venue"}),hide_index=True,width="stretch")

else:
    st.subheader("How I made the prediction")
    st.markdown("**1. Start with real T20I results.** I collected historical men's T20I results from 2022 up to the pre-match cutoff. Matches with no winner are excluded.")
    st.markdown("**2. Compare the teams before the match.** The predictor looks at recent wins and losses, previous meetings, team strength, experience, venue record and rest days.")
    st.markdown("**3. Test on later matches.** I trained on older results and checked the predictions against later games, so the model could not see future results.")
    st.markdown("**4. Make today's call.** I compared three models and selected the one that performed best on the validation period. It estimates the chance of each team winning.")
    st.markdown("**What it cannot tell us:** playing XI, toss, pitch, weather, individual runs or wickets. This is a team-result forecast, not a certainty.")
    c1,c2=st.columns(2)
    c1.metric("Historical matches",f"{report['match_count']:,}")
    c2.metric("Last result in dataset",str(report["max_date"]))
    st.caption("Sources: Cricsheet, BCCI scorecards, and Cricbuzz (Afghanistan supplement). ESPNcricinfo was not accessible; coverage is not exhaustive.")
    with st.expander("Technical details & data downloads"):
        st.markdown("Logistic Regression, Random Forest and XGBoost were compared using chronological evaluation. XGBoost was chosen using validation log loss. All three metrics can be downloaded below.")
        st.dataframe(bundle["metrics"],hide_index=True,width="stretch")
        st.download_button("Download evaluation CSV",bundle["metrics"].to_csv(index=False),"metrics.csv","text/csv")
        st.download_button("Download match results CSV",matches.to_csv(index=False),"matches.csv","text/csv")
        for warning in report["warnings"]: st.caption(warning)
