"""The Cricket Decoded — prediction-only T20I dashboard."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from html import escape
import streamlit as st
from config import ROOT,TARGET,TEAM_A,TEAM_B,VENUE
from dashboard_data import load_dashboard_data,load_scenario_model
from forecast_extras import load_extras,score_prediction,chase_prediction

DEFAULT=(TEAM_A,TEAM_B,VENUE)
st.set_page_config(page_title="The Cricket Decoded | T20I Predictions",layout="wide",page_icon="🏏",initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT/'assets/prediction.css').read_text(encoding='utf-8')}</style>",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def dashboard(): return load_dashboard_data()

@st.cache_resource(show_spinner=False)
def native_model(report): return load_scenario_model(report)

@st.cache_data(show_spinner=False,max_entries=64)
def predict_match(a,b,ground,_bundle,data_hash):
    if (a,b,ground)==DEFAULT: return _bundle["forecast"]
    from predict import prediction
    return prediction({"model":native_model(_bundle["report"]),"report":_bundle["report"]},_bundle["matches"],a,b,ground)

@st.cache_resource(show_spinner=False)
def extras(_matches,data_hash):
    return load_extras(_matches)

def card(title,body,note="",side="neutral"):
    st.markdown(f'<div class="prediction-card {side}"><div class="card-label">{escape(title)}</div>{body}<div class="card-note">{escape(note)}</div></div>',unsafe_allow_html=True)

def winner_panel(result):
    a,b=result["team_a"],result["team_b"];p,q=result["probability_a"],result["probability_b"]
    winner=a if p>q else b if q>p else "No clear favourite"
    st.markdown(f"""
    <section class="winner-panel"><div class="card-label">PRE-MATCH WINNER PREDICTION</div>
    <h2>{escape(winner)}</h2><div class="prob-row"><div><span>{escape(a)}</span><strong class="blue">{p:.1%}</strong></div><div><span>{escape(b)}</span><strong class="gold">{q:.1%}</strong></div></div>
    <div class="prob-track"><div class="blue-fill" style="width:{100*p:.6f}%"></div><div class="gold-fill" style="width:{100*q:.6f}%"></div></div>
    <div class="card-note">Estimated chance of winning before play, assuming a decisive result.</div></section>
    """,unsafe_allow_html=True)

def score_panel(model,h,first,other,ground,side):
    projected=score_prediction(model,h,first,other,ground)
    if projected is None:
        card(f"{first} bats first","<h3>Not enough data</h3>","No score projection for this pairing.",side)
        return
    estimate,low,high=projected
    card(f"{first} bats first",f'<div class="projected">{estimate}<small> runs</small></div><div class="range-track"><span></span></div><div class="range-label"><span>{low}</span><span>{high}</span></div>',"Expected 20-over innings total · approximate prediction range.",side)

try:
    bundle=dashboard()
except Exception as exc:
    st.error(f"Prediction data unavailable: {exc}")
    st.stop()
matches,report=bundle["matches"],bundle["report"]
teams=sorted(set(matches.team_a)|set(matches.team_b))
grounds=sorted(set(matches.venue)|{VENUE})
st.markdown('<header class="masthead"><div class="brand">THE CRICKET DECODED</div><h1>T20I Match Predictor</h1></header>',unsafe_allow_html=True)
with st.container(border=True):
    left,right,venue=st.columns(3)
    with left: a=st.selectbox("Team A",teams,index=teams.index(TEAM_A),key="team_a_picker")
    with right: b=st.selectbox("Team B",teams,index=teams.index(TEAM_B),key="team_b_picker")
    with venue: ground=st.selectbox("Venue",grounds,index=grounds.index(VENUE),key="venue_picker")
    current=(a,b,ground)
    if current==DEFAULT:
        st.caption("India vs Sri Lanka · 3rd T20I · 27 December 2026 · 7:00 PM IST · Pune")
    else:
        st.caption("Hypothetical match · 27 December 2026")
    left,right=st.columns(2)
    order_options=["Not known yet",a,b] if a!=b else ["Not known yet",a]
    with left: batting=st.selectbox("Team batting first",order_options,key="first_"+a+"_"+b)
    with right: target=st.number_input("Target to chase (optional)",min_value=1,max_value=400,value=None,step=1,placeholder="Enter actual or hypothetical target")
    if a==b:
        st.warning("Select two different teams.")
    else:
        st.button("Predict match",type="primary",width="stretch",key="predict_button",on_click=lambda:st.session_state.update(submitted=(a,b,ground,batting,target)))

if "submitted" not in st.session_state:
    st.session_state.submitted=(*DEFAULT,"Not known yet",None)
if a!=b:
    if st.session_state.submitted!=(a,b,ground,batting,target):
        st.info("Select Predict match to calculate your updated forecast.")
    else:
        try:
            result=predict_match(a,b,ground,bundle,report["data_sha256"])
            winner_panel(result)
        except Exception as exc:
            st.error(f"Winner prediction unavailable: {exc}")
        try:
            model,h=extras(matches,report["data_sha256"])
            st.markdown("### Projected first-innings score")
            if batting=="Not known yet":
                cols=st.columns(2)
                with cols[0]: score_panel(model,h,a,b,ground,"a")
                with cols[1]: score_panel(model,h,b,a,ground,"b")
                st.caption("Alternative projections depending on which team bats first, not scores for both innings.")
            else:
                other=b if batting==a else a
                score_panel(model,h,batting,other,ground,"a" if batting==a else "b")
            if target is not None:
                st.markdown("### Chase prediction")
                if batting=="Not known yet":
                    st.info("Choose the team batting first to calculate a chase prediction.")
                else:
                    chasing=b if batting==a else a
                    chance=chase_prediction(model,h,batting,chasing,ground,target)
                    if chance is None:
                        st.info("No reliable chase prediction for this target and pairing within the model's training coverage.")
                    else:
                        pick=chasing if chance>.5 else batting if chance<.5 else "No clear favourite"
                        card(f"Winner if the target is {target}",f'<h2>{escape(pick)}</h2><div class="prob-row"><div><span>{escape(chasing)} chase win</span><strong class="blue">{chance:.1%}</strong></div><div><span>{escape(batting)} defend win</span><strong class="gold">{1-chance:.1%}</strong></div></div><div class="prob-track"><div class="blue-fill" style="width:{100*chance:.6f}%"></div><div class="gold-fill" style="width:{100*(1-chance):.6f}%"></div></div>',"Conditional prediction at the start of the chase; not a live ball-by-ball forecast.")
        except Exception as exc:
            st.warning(f"Score or chase prediction unavailable: {exc}")
st.caption("Historical data before 27 December 2026 · Cricsheet, BCCI and Cricbuzz · Coverage is partial.")
with st.expander("How the predictions work"):
    st.write("Match winner: compares team strength, recent results and venue experience. Score: learns from previous first-innings totals and the teams' past batting and bowling. Chase: combines the target with the teams' experience and form. The score range reflects uncertainty measured on later games. All models are tested on games after training, with no match-day result used.")
    st.caption("No historical stats tables are displayed. These are statistical estimates, not guarantees. The pre-match winner probability is independent of the batting-order and target selections; the chase forecast applies only after the target is set. No confirmed squad, pitch or weather inputs are assumed.")
