"""Single-screen T20I match scenario and prediction dashboard."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from html import escape
import pandas as pd
import streamlit as st
from config import ROOT,TARGET,TEAM_A,TEAM_B,VENUE,PROCESSED
from dashboard_data import load_dashboard_data,load_scenario_model
from forecast_extras import load_extras,score_prediction,chase_prediction,order_prediction
from series_supplement import load_series,merge_series

DEFAULT=(TEAM_A,TEAM_B,VENUE)
st.set_page_config(page_title="The Cricket Decoded | T20I Match Predictor",layout="wide",page_icon="🏏",initial_sidebar_state="collapsed")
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
def extras(_matches,data_hash): return load_extras(_matches)

@st.cache_data(show_spinner=False)
def evidence_data(_matches,data_hash):
    paths=["player_leaders_2026.csv","venue_context.csv","team_innings_record.csv","match_context.csv.gz"]
    p,v,s,c=merge_series(_matches,*[pd.read_csv(PROCESSED/path) for path in paths])
    return p,v,s,c,pd.read_csv(PROCESSED/"player_battles.csv.gz")

def card(title,body,note="",side="neutral"):
    st.markdown(f'<div class="prediction-card {side}"><div class="card-label">{escape(title)}</div>{body}<div class="card-note">{escape(note)}</div></div>',unsafe_allow_html=True)

def winner_panel(a,b,p,label,note):
    q=1-p
    winner=a if p>q else b if q>p else "No clear favourite"
    st.markdown(f'<section class="winner-panel"><div class="card-label">{escape(label)}</div><h2>{escape(winner)}</h2><div class="prob-row"><div><span>{escape(a)}</span><strong class="blue">{p:.1%}</strong></div><div><span>{escape(b)}</span><strong class="gold">{q:.1%}</strong></div></div><div class="prob-track"><div class="blue-fill" style="width:{100*p:.6f}%"></div><div class="gold-fill" style="width:{100*q:.6f}%"></div></div><div class="card-note">{escape(note)}</div></section>',unsafe_allow_html=True)

def score_panel(model,h,first,other,ground,side):
    projected=score_prediction(model,h,first,other,ground)
    if projected is None:
        card(f"{first} bats first","<h3>Not enough data</h3>","No score projection for this pairing.",side)
        return
    estimate,low,high=projected
    card(f"{first} bats first",f'<div class="projected">{estimate}<small> runs</small></div><div class="range-track"><span></span></div><div class="range-label"><span>{low}</span><span>{high}</span></div>',"Expected 20-over innings total · approximate prediction range.",side)

def rate(n,d):
    return f"{n/d:.1%} ({n}/{d})" if d else "No data"

def player_rows(players,t,squads,unavailable):
    rows=players[players.team==t].copy()
    if squads:
        aliases={alias:name for name,alias in squads[t].items() if alias and name not in unavailable}
        rows=rows[rows.player.isin(aliases)].copy();rows["player"]=rows.player.map(aliases)
    return rows

def supporting_records(matches,a,b,ground,squads,absent):
    p,v,s,c,battles=evidence_data(matches,report["data_sha256"])
    st.markdown("### Match analysis")
    with st.expander("Team form, top batters & top bowlers"):
        st.caption("Recorded historical evidence, not predicted player performances. Available series squad only when verified.")
        for col,t in zip(st.columns(2),[a,b]):
            with col:
                st.markdown(f"**{escape(t)}**")
                rows=matches[(matches.team_a==t)|(matches.team_b==t)].sort_values(["date","match_id"])
                recent=rows.tail(10);year=rows[rows.date.map(lambda d:d.year)==2025]
                ch=c[c.chasing==t]
                st.write("Win rate since 2022:",rate((rows.winner==t).sum(),len(rows)))
                st.write("Chasing win rate:",rate((ch.winner==t).sum(),len(ch)))
                st.write("Recent form:",rate((recent.winner==t).sum(),len(recent)))
                st.write("2025 win rate:",rate((year.winner==t).sum(),len(year)))
                pr=player_rows(p,t,squads,absent[t])
                bat=pr[pr.balls_faced>0].sort_values(["runs","balls_faced"],ascending=False).head(5).copy()
                bowl=pr[pr.legal_balls>0].sort_values(["wickets","legal_balls"],ascending=False).head(5).copy()
                bat["Strike rate"]=(100*bat.runs/bat.balls_faced).round(1)
                bowl["Economy"]=(6*bowl.runs_conceded/bowl.legal_balls).round(2)
                st.markdown("**Top batters · 2026 recorded**")
                st.dataframe(bat[["player","runs","Strike rate"]].rename(columns={"player":"Player","runs":"Runs"}),hide_index=True,width="stretch")
                st.markdown("**Top bowlers · 2026 recorded**")
                st.dataframe(bowl[["player","wickets","Economy"]].rename(columns={"player":"Player","wickets":"Wickets"}),hide_index=True,width="stretch")
    with st.expander("Venue & head-to-head"):
        at=v[v.venue==ground]
        if len(at):
            row=at.iloc[0];n=int(row.matches)
            for col,label,value in zip(st.columns(4),["Avg 1st innings","Batting-first wins","Chasing wins","Matches"],[f"{row.first_innings_runs/n:.1f}",rate(row.bat_first_wins,n),rate(row.chase_wins,n),str(n)]):
                col.metric(label,value)
        else: st.caption("No verified full-innings records at this venue.")
        pair=matches[((matches.team_a==a)&(matches.team_b==b))|((matches.team_a==b)&(matches.team_b==a))].sort_values(["date","match_id"])
        if len(pair):
            st.write(f"{a}: {(pair.winner==a).sum()} wins · {b}: {(pair.winner==b).sum()} wins · {len(pair)} decisive meetings since 2022")
            st.markdown("**Recent head-to-head results**")
            st.dataframe(pair[["date","winner","venue"]].tail(5).iloc[::-1],hide_index=True,width="stretch")
        else: st.caption("No recorded head-to-head results.")
    with st.expander("Player battles"):
        st.caption("Historical direct matchups, 12+ balls faced. December scorecards lack verified direct matchup splits.")
        for col,bat,bowl in zip(st.columns(2),[a,b],[b,a]):
            with col:
                st.markdown(f"**{escape(bat)} vs {escape(bowl)}**")
                rows=battles[(battles.batting_team==bat)&(battles.bowling_team==bowl)].copy()
                if squads:
                    ba={x:n for n,x in squads[bat].items() if x and n not in absent[bat]}
                    bo={x:n for n,x in squads[bowl].items() if x and n not in absent[bowl]}
                    rows=rows[rows.batter.isin(ba)&rows.bowler.isin(bo)].copy()
                    rows["batter"]=rows.batter.map(ba);rows["bowler"]=rows.bowler.map(bo)
                if rows.empty: st.caption("No qualifying verified matchups.")
                else:
                    rows["Strike rate"]=(100*rows.runs/rows.balls).round(1)
                    st.dataframe(rows.sort_values(["balls","dismissals"],ascending=False).head(8)[["batter","bowler","runs","balls","dismissals","Strike rate"]],hide_index=True,width="stretch")

try:
    bundle=dashboard()
except Exception as exc:
    st.error(f"Prediction data unavailable: {exc}");st.stop()
matches,report=bundle["matches"],bundle["report"]
teams=sorted(set(matches.team_a)|set(matches.team_b))
grounds=sorted(set(matches.venue)|{VENUE})
st.markdown('<header class="masthead"><div class="brand">THE CRICKET DECODED</div><h1>T20I Match Predictor</h1></header>',unsafe_allow_html=True)
st.markdown("### Select teams")
left,right=st.columns(2,gap="medium")
published=load_series()["squads"]
with left:
    with st.container(border=True,key="team_a_panel"):
        a=st.selectbox("Team A",teams,index=teams.index(TEAM_A),key="team_a_picker")
with right:
    with st.container(border=True,key="team_b_panel"):
        b=st.selectbox("Team B",teams,index=teams.index(TEAM_B),key="team_b_picker")
squads=published if {a,b}=={TEAM_A,TEAM_B} else None
absent={a:[],b:[]}
if squads:
    for col,t,side in zip(st.columns(2,gap="medium"),[a,b],["a","b"]):
        with col:
            with st.container(border=True,key="squad_"+side):
                absent[t]=st.pills(f"{t} · mark unavailable players",list(squads[t]),selection_mode="multi",default=[],key="absent_"+t,width="stretch",wrap=True)
    st.caption("Unavailable players are excluded from player analysis, but do not change the team probabilities.")
else: st.caption("Verified series squad selections are available for India vs Sri Lanka only.")

st.markdown("### Match setup")
with st.container(border=True,key="venue_panel"):
    ground=st.selectbox("Venue",grounds,index=grounds.index(VENUE),key="venue_picker")
    if (a,b,ground)==DEFAULT: st.caption("3rd T20I · 27 December 2026 · 7:00 PM IST · Pune")
with st.container(border=True,key="pitch_panel"):
    pitch=st.pills("Pitch type",["Not known","Flat / high-scoring","Pace-friendly","Spin-friendly","Swing / seam","Dry / dusty"],default="Not known",required=True,key="pitch",width="stretch",wrap=True)

c1,c2=st.columns([1.3,1],gap="medium")
opts=["Not known",a,b] if a!=b else ["Not known",a]
with c1:
    with st.container(border=True,key="toss_panel"):
        toss=st.pills("Toss winner",opts,default="Not known",required=True,key="toss_"+a+"_"+b,width="stretch",wrap=True)
        decision=st.segmented_control("Decision",["Bat","Field"],default="Bat",required=True,key="decision",disabled=toss=="Not known",width="stretch")
with c2:
    with st.container(border=True,key="time_panel"):
        timing=st.segmented_control("Match time",["Unknown","Day","Night"],default="Night" if (a,b,ground)==DEFAULT else "Unknown",required=True,key="match_time",width="stretch")
        st.caption("Pitch and match time are scenario details only.")

first=None if toss=="Not known" else toss if decision=="Bat" else b if toss==a else a
known_chaser=None if first is None else (b if first==a else a)
with st.container(border=True,key="target_panel"):
    st.markdown("**Target / chase**")
    c1,c2=st.columns(2,gap="medium")
    with c1: target=st.number_input("Target runs (optional)",min_value=1,max_value=400,value=None,step=1,placeholder="Leave blank before the innings",key="target")
    with c2: chosen=st.pills("Chasing team",["Auto / not known",a,b] if a!=b else ["Auto / not known",a],default="Auto / not known",required=True,key="chaser_"+a+"_"+b,width="stretch",wrap=True)
chasing=known_chaser if chosen=="Auto / not known" else chosen
conflict=known_chaser is not None and chasing!=known_chaser
if first is None and chasing is not None: first=b if chasing==a else a
scenario=(a,b,ground,pitch,toss,decision,timing,target,chosen,tuple(absent[a]),tuple(absent[b]))
if st.session_state.get("submitted")!=scenario:
    st.session_state.submitted=None
if a==b:
    st.warning("Select two different teams.")
elif conflict:
    st.warning("The chasing team conflicts with the toss decision. Choose Auto or the correct team.")
elif target is not None and chasing is None:
    st.warning("Choose a chasing team or enter the toss result before predicting a target.")
else:
    clicked=st.button("PREDICT WINNER",type="primary",width="stretch",key="predict_button")
    if clicked: st.session_state.submitted=scenario
valid=a!=b and not conflict and not (target is not None and chasing is None)
if valid and st.session_state.get("submitted")==scenario:
    st.markdown("### Prediction results")
    try:
        result=predict_match(a,b,ground,bundle,report["data_sha256"])
        model,h=extras(matches,report["data_sha256"])
        primary=result["probability_a"]
        label="PRE-MATCH WINNER PREDICTION";note="Estimated chance of winning before play, assuming a decisive result."
        if first is not None:
            chase=order_prediction(model,h,first,chasing,ground)
            if chase is not None:
                primary=chase if chasing==a else 1-chase
                label="WINNER PREDICTION · INNINGS ORDER KNOWN";note="Uses the selected batting order, without an innings target."
            if target is not None:
                chance=chase_prediction(model,h,first,chasing,ground,target)
                if chance is not None:
                    primary=chance if chasing==a else 1-chance
                    label=f"CHASE WINNER PREDICTION · TARGET {target}";note="Conditional on the entered target, at the start of a full chase."
                else: st.warning("Target/pairing outside reliable chase model coverage. Showing the available earlier-stage forecast instead.")
        winner_panel(a,b,primary,label,note)
        st.markdown("### Predicted first-innings score")
        if first is None:
            cols=st.columns(2)
            with cols[0]: score_panel(model,h,a,b,ground,"a")
            with cols[1]: score_panel(model,h,b,a,ground,"b")
            st.caption("Alternative projections depending on who bats first.")
        else:
            score_panel(model,h,first,chasing,ground,"a" if first==a else "b")
        st.markdown("### Chase prediction")
        if target is None: st.caption("Enter a target and chasing team to predict the chase.")
        else: st.caption("The conditional result is shown in the winner card above.")
        st.caption(f"Scenario: {pitch} pitch · {timing} match · {sum(len(x) for x in absent.values())} marked unavailable. Pitch/time and absences are not used to change the team probability.")
        supporting_records(matches,a,b,ground,squads,absent)
    except Exception as exc:
        st.error(f"Prediction unavailable: {exc}")
elif valid:
    st.info("Select PREDICT WINNER to reveal the complete prediction.")
st.caption("Cricsheet, BCCI and Cricbuzz · Data before 27 December 2026 · Coverage is partial.")
with st.expander("How the predictions work"):
    st.write("The winner model uses team strength, form and venue. The innings-order model uses which team bats first. The chase model uses the target, and the score model estimates a full first innings. These were trained on older matches and tested on later matches. Pitch type, time and player availability are recorded scenario details; they do not change probabilities because suitable training data is unavailable.")
