"""Single-screen T20I match scenario and prediction dashboard."""
import os
import json
import hashlib
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from html import escape
import pandas as pd
import streamlit as st
from config import ROOT,TARGET,TEAM_A,TEAM_B,VENUE,PROCESSED
from dashboard_data import load_dashboard_data,load_scenario_model
from forecast_extras import load_extras,score_prediction,chase_prediction,order_prediction
from series_supplement import load_series

DEFAULT=(TEAM_A,TEAM_B,VENUE)
st.set_page_config(page_title="The Cricket Decoded | T20I Match Predictor",layout="wide",page_icon="🏏",initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT/'assets/prediction.css').read_text(encoding='utf-8')}</style>",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def dashboard(): return load_dashboard_data()

@st.cache_resource(show_spinner=False)
def native_model(report): return load_scenario_model(report)

@st.cache_data(show_spinner=False,max_entries=64)
def predict_match(a,b,ground,_bundle,data_hash):
    if (a,b,ground)==DEFAULT and _bundle["forecast"].get("explanations"): return _bundle["forecast"]
    from predict import prediction
    return prediction({"model":native_model(_bundle["report"]),"report":_bundle["report"]},_bundle["matches"],a,b,ground)

@st.cache_resource(show_spinner=False)
def extras(_matches,data_hash): return load_extras(_matches)

@st.cache_data(show_spinner=False)
def evidence_data(_matches,data_hash,career_hash):
    p=pd.read_csv(PROCESSED/"career_recent_players.csv.gz")
    career=pd.read_csv(PROCESSED/"career_players.csv.gz")
    battles=pd.read_csv(PROCESSED/"career_battles.csv.gz")
    history=pd.read_csv(PROCESSED/"career_results.csv.gz",dtype={"match_id":str})
    history["date"]=pd.to_datetime(history.date).dt.date
    full=pd.read_csv(PROCESSED/"career_context.csv.gz",dtype={"match_id":str})
    venue_all=full.assign(first_innings_runs=full.target-1,bat_first_wins=(full.winner==full.batting_first).astype(int),chase_wins=(full.winner==full.chasing).astype(int)).groupby("venue",as_index=False).agg(matches=("match_id","size"),first_innings_runs=("first_innings_runs","sum"),bat_first_wins=("bat_first_wins","sum"),chase_wins=("chase_wins","sum"))
    meta=json.loads((PROCESSED/"career_evidence.json").read_text())
    return p,venue_all,full,battles,history,career,meta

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

def button_picker(label, options, preferred, default, key):
    """Searchable visible chips. No popup or dropdown, and retain selected option."""
    current=st.session_state.get(key,default)
    q=st.text_input(f"Search {label.lower()}",key=key+"_search",placeholder=f"Type a {label.lower()} name").strip().casefold()
    if q:
        shown=[x for x in options if q in x.casefold()][:14]
        if not shown: st.caption("No matches found.")
    else:
        shown=[x for x in preferred if x in options]
    shown=list(dict.fromkeys([current,*shown])) if current in options else list(dict.fromkeys([default,*shown]))
    return st.pills(label,shown,default=current if current in shown else default,required=True,key=key,width="stretch",wrap=True)

def plain_table(frame, empty="No verified records for this selection."):
    if frame.empty:
        st.caption(empty);return
    headings="".join(f"<th>{escape(str(c))}</th>" for c in frame.columns)
    rows="".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in frame.itertuples(index=False,name=None))
    st.markdown(f'<div class="plain-table"><table><thead><tr>{headings}</tr></thead><tbody>{rows}</tbody></table></div>',unsafe_allow_html=True)

def supporting_records(matches,a,b,ground,squads,absent):
    evidence_hash=hashlib.sha256((PROCESSED/"career_evidence.json").read_bytes()).hexdigest()
    p,v,c,battles,history,career,meta=evidence_data(matches,report["data_sha256"],evidence_hash)
    st.markdown("### Player battles")
    if not squads: st.caption("Current squads not verified for this pairing; displayed players had recorded 2026 activity and may not be selected.")
    st.caption(f"Career T20I encounters from {meta['first_date'][:4]} to {meta['last_archive_date']} · {meta['archive_matches']:,} archived matches. Players with recorded 2026 activity, filtered to verified squads when available; no IPL or ODI data. Fewer than 24 balls: no advantage assigned.")
    for col,bat,bowl,side in zip(st.columns(2),[a,b],[b,a],["a","b"]):
        with col:
            with st.container(border=True,key="battle_"+side):
                st.markdown(f"**{escape(bat)} batters vs {escape(bowl)} bowlers**")
                rows=battles[(battles.batting_team==bat)&(battles.bowling_team==bowl)].copy()
                if squads:
                    ba={x:n for n,x in squads[bat].items() if x and n not in absent[bat]}
                    bo={x:n for n,x in squads[bowl].items() if x and n not in absent[bowl]}
                    rows=rows[rows.batter.isin(ba)&rows.bowler.isin(bo)].copy()
                    rows["batter"]=rows.batter.map(ba);rows["bowler"]=rows.bowler.map(bo)
                rows=rows[rows.balls>0].copy()
                rows["SR"]=(100*rows.runs/rows.balls).round(1)
                rows["Matchup"]=rows.apply(lambda r: "Small sample · no edge assigned" if r.balls<24 else "Bowler advantage" if r.dismissals>=3 and r.SR<130 else "Batter advantage" if r.SR>=150 and r.dismissals/r.balls<=0.05 else "Contested",axis=1) if len(rows) else pd.Series(dtype=str)
                if rows.empty: st.caption("No recorded head-to-head deliveries for the eligible players in the available archive.")
                for r in rows.sort_values(["balls","dismissals"],ascending=False).head(4).itertuples(index=False):
                    metrics=[("Runs",r.runs),("Balls",r.balls),("Outs",r.dismissals),("Strike rate",r.SR)]
                    st.markdown('<div class="battle-tile"><div class="battle-kind">'+escape(str(r.Matchup))+'</div><div class="battle-names">'+escape(str(r.batter))+' <span>vs</span> '+escape(str(r.bowler))+'</div><div class="battle-metrics">'+''.join(f'<div><strong>{escape(str(v))}</strong><span>{escape(k)}</span></div>' for k,v in metrics)+'</div><div class="card-note">'+escape(f"{r.matches} T20I match{'es' if r.matches!=1 else ''} · {r.first_date} to {r.last_date}")+'</div></div>',unsafe_allow_html=True)
    st.markdown("### Supporting match evidence")
    st.caption(f"Historical evidence, not player forecasts · {len(history):,} decisive results through {meta['last_result_date']}; venue/chase records use standard 20-over matches only. Archive coverage is incomplete.")
    for col,t,side in zip(st.columns(2),[a,b],["a","b"]):
        with col:
            with st.container(border=True,key="analysis_"+side):
                st.markdown(f"**{escape(t)}**")
                rows=history[(history.team_a==t)|(history.team_b==t)].sort_values(["date","match_id"])
                recent=rows.tail(10);last3=rows.tail(3);last5=rows.tail(5);year=rows[rows.date.map(lambda d:d.year)==2025]
                ch=c[c.chasing==t]
                metrics=[("Recorded career win rate",rate((rows.winner==t).sum(),len(rows))),("Chase win rate",rate((ch.winner==t).sum(),len(ch))),("Last 3 wins",rate((last3.winner==t).sum(),len(last3))),("Last 5 wins",rate((last5.winner==t).sum(),len(last5))),("Recent form · last 10",rate((recent.winner==t).sum(),len(recent))),("2025 win rate",rate((year.winner==t).sum(),len(year)))]
                st.markdown('<div class="evidence-grid">'+''.join(f'<div><span>{escape(k)}</span><strong>{escape(val)}</strong></div>' for k,val in metrics)+'</div>',unsafe_allow_html=True)
                pr=player_rows(p,t,squads,absent[t])
                bat=pr[pr.balls_faced>0].sort_values(["runs","balls_faced"],ascending=False).head(5).copy()
                bowl=pr[pr.legal_balls>0].sort_values(["wickets","legal_balls"],ascending=False).head(5).copy()
                career_rows=player_rows(career,t,squads,absent[t])
                career_by_name=career_rows.groupby("player")[["runs","wickets"]].sum()
                bat["Career runs"]=bat.player.map(career_by_name.runs).astype("Int64")
                bowl["Career wickets"]=bowl.player.map(career_by_name.wickets).astype("Int64")
                bat["Strike rate"]=(100*bat.runs/bat.balls_faced).round(1)
                bowl["Economy"]=(6*bowl.runs_conceded/bowl.legal_balls).round(2)
                st.markdown("**Top batters · 2026 recorded**")
                if squads and absent[t]:
                    original=p[(p.team==t)&p.player.isin([squads[t].get(n) for n in absent[t]])]
                    total=p[p.team==t]
                    run_share=original.runs.sum()/total.runs.sum() if total.runs.sum()>0 else 0
                    wicket_share=original.wickets.sum()/total.wickets.sum() if total.wickets.sum()>0 else 0
                    st.caption(f"Marked unavailable players account for {run_share:.1%} of recorded 2026 runs and {wicket_share:.1%} of wickets in this team dataset. Historical contribution, not predicted probability impact.")
                plain_table(bat[["player","runs","Strike rate","Career runs"]].rename(columns={"player":"Player","runs":"Runs"}))
                st.markdown("**Top bowlers · 2026 recorded**")
                plain_table(bowl[["player","wickets","Economy","Career wickets"]].rename(columns={"player":"Player","wickets":"Wickets"}))
    with st.container(border=True,key="result_venue"):
        st.markdown(f"**Venue · {escape(ground)}**")
        at=v[v.venue==ground]
        if len(at):
            row=at.iloc[0];n=int(row.matches)
            metrics=[("Avg 1st innings",f"{row.first_innings_runs/n:.1f}"),("Batting-first wins",rate(row.bat_first_wins,n)),("Chasing wins",rate(row.chase_wins,n)),("Recorded matches",str(n))]
            st.markdown('<div class="evidence-grid four">'+''.join(f'<div><span>{escape(k)}</span><strong>{escape(val)}</strong></div>' for k,val in metrics)+'</div>',unsafe_allow_html=True)
        else: st.caption("No verified full-innings records at this venue.")
    with st.container(border=True,key="result_h2h"):
        st.markdown("**Head-to-head · recorded T20I history**")
        pair=history[((history.team_a==a)&(history.team_b==b))|((history.team_a==b)&(history.team_b==a))].sort_values(["date","match_id"])
        if len(pair):
            wa=int((pair.winner==a).sum());wb=int((pair.winner==b).sum())
            st.markdown(f'<div class="prob-row compact"><div><span>{escape(a)}</span><strong class="blue">{wa} wins</strong></div><div><span>{escape(b)}</span><strong class="gold">{wb} wins</strong></div></div><div class="prob-track"><div class="blue-fill" style="width:{100*wa/len(pair):.6f}%"></div><div class="gold-fill" style="width:{100*wb/len(pair):.6f}%"></div></div>',unsafe_allow_html=True)
            st.markdown("**Recent head-to-head results**")
            plain_table(pair[["date","winner","venue"]].tail(5).iloc[::-1].rename(columns={"date":"Date","winner":"Winner","venue":"Venue"}))
        else: st.caption("No recorded head-to-head results.")

try:
    bundle=dashboard()
except Exception as exc:
    st.error(f"Prediction data unavailable: {exc}");st.stop()
matches,report=bundle["matches"],bundle["report"]
teams=sorted(set(matches.team_a)|set(matches.team_b))
grounds=sorted(set(matches.venue)|{VENUE})
st.markdown('<header class="masthead"><div class="brand">THE CRICKET DECODED</div><h1>T20I Match Predictor</h1></header>',unsafe_allow_html=True)
published=load_series()["squads"]
left,versus,right=st.columns([5,1,5],gap="small")
with left:
    with st.container(border=True,key="team_a_panel"):
        st.markdown('<div class="team-kicker blue">TEAM A</div>',unsafe_allow_html=True)
        a=st.selectbox("Team A",teams,index=teams.index(TEAM_A),key="team_a_picker",label_visibility="collapsed")
with versus:
    st.markdown('<div class="versus-mark">VS</div>',unsafe_allow_html=True)
with right:
    with st.container(border=True,key="team_b_panel"):
        st.markdown('<div class="team-kicker gold">TEAM B</div>',unsafe_allow_html=True)
        b=st.selectbox("Team B",teams,index=teams.index(TEAM_B),key="team_b_picker",label_visibility="collapsed")
with st.container(border=True,key="venue_panel"):
    ground=st.selectbox("Venue",grounds,index=grounds.index(VENUE),key="venue_picker")
    if (a,b,ground)==DEFAULT: st.caption("India vs Sri Lanka · 3rd T20I · 27 December 2026 · Pune")
squads=published if {a,b}=={TEAM_A,TEAM_B} else None
absent={a:[],b:[]}
# Pre-toss forecast: no unknown future match inputs required.
pitch="Not known"
timing="Unknown"
toss="Not known"
decision="Bat"
first=None
chasing=None
target=None
chosen="Auto / not known"
invalid_target=False
conflict=False
scenario=(a,b,ground,pitch,toss,decision,timing,target,chosen,tuple(absent[a]),tuple(absent[b]))
if st.session_state.get("submitted")!=scenario:
    st.session_state.submitted=None
if invalid_target:
    st.warning("Enter a target from 1 to 400 runs, or leave it blank.")
elif a==b:
    st.warning("Select two different teams.")
elif conflict:
    st.warning("The chasing team conflicts with the toss decision. Choose Auto or the correct team.")
elif target is not None and chasing is None:
    st.warning("Choose a chasing team or enter the toss result before predicting a target.")
else:
    clicked=st.button("PREDICT WINNER",type="primary",width="stretch",key="predict_button")
    if clicked: st.session_state.submitted=scenario
valid=not invalid_target and a!=b and not conflict and not (target is not None and chasing is None)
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
        if target is None:
            st.caption("Conditional chase chances at projected first-innings totals plus one run.")
            for col,bat,bowl in zip(st.columns(2),[a,b],[b,a]):
                with col:
                    if first is not None and bat!=first: continue
                    projection=score_prediction(model,h,bat,bowl,ground)
                    if projection is not None:
                        hypothetical=projection[0]+1
                        chance=chase_prediction(model,h,bat,bowl,ground,hypothetical)
                        if chance is not None:
                            card(f"{bowl} chasing {hypothetical}",f'<div class="projected">{chance:.1%}</div>',"Conditional chase chance at projected target.","a" if bowl==a else "b")
        else: st.caption("The conditional result is shown in the winner card above.")
        st.caption("Pre-toss forecast · historical data only.")
        st.markdown("### What drives the prediction")
        from features import LABELS
        factors=sorted(result.get("explanations",[]),key=lambda x:abs(x["probability_change_pp"]),reverse=True)
        st.caption("Pre-match model sensitivity: change in Team A probability when each feature is neutralised separately. Not additive.")
        for factor in factors:
            delta=float(factor["probability_change_pp"])
            fav=a if delta>0 else b if delta<0 else "Neither"
            colour="#61d6ff" if delta>0 else "#ffba73" if delta<0 else "#8397aa"
            maximum=max([abs(float(x["probability_change_pp"])) for x in factors]+[0.01])
            st.markdown(f'<div class="factor-line"><span>{escape(LABELS.get(factor["feature"],factor["feature"]))}</span><strong>{escape(fav)} · {delta:+.1f} pp</strong></div><div class="factor-track"><div style="width:{100*abs(delta)/maximum:.2f}%;background:{colour}"></div></div>',unsafe_allow_html=True)
        st.markdown("### Match analysis")
        favourite=a if primary>.5 else b if primary<.5 else "Neither team"
        st.write(f"{favourite} has the higher estimated winning chance ({max(primary,1-primary):.1%})." if primary!=.5 else "The model gives both teams equal winning chances.")
        if factors:
            lead=factors[0]
            st.write(f"The largest pre-match sensitivity is {LABELS.get(lead['feature'],lead['feature']).lower()} ({abs(lead['probability_change_pp']):.1f} percentage points).")
        supporting_records(matches,a,b,ground,squads,absent)
    except Exception as exc:
        st.error(f"Prediction unavailable: {exc}")
elif valid:
    st.info("Select PREDICT WINNER to reveal the complete prediction.")
st.caption("Cricsheet, BCCI and Cricbuzz · Pre-match cutoff: 27 December 2026 · Scorecard-only matches cannot supply player battles; Afghanistan ball-by-ball data is unavailable in Cricsheet.")
if valid and st.session_state.get("submitted")==scenario:
    st.markdown("### How the predictions work")
    st.caption("Team strength, recent form and venue drive the pre-toss model. First-innings totals and conditional chase scenarios use separate models. Player records are historical evidence, not individual performance forecasts. Predictions are estimates.")
