"""The Cricket Decoded: T20I match centre, based only on recorded results."""
from html import escape
import json
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import pandas as pd
import streamlit as st
from config import ROOT,TARGET,TEAM_A,TEAM_B,VENUE
from dashboard_data import load_dashboard_data,load_scenario_model

A_COLOR="#55D4FF"; B_COLOR="#FFB469"; W_COLOR="#55DCAE"; L_COLOR="#FF8BA8"
PANEL="#10233B"; TEXT="#F3F7FD"; MUTED="#B2C5DB"; GRID="#294762"
DEFAULT=(TEAM_A,TEAM_B,VENUE)
st.set_page_config(page_title="The Cricket Decoded | T20I Match Centre",layout="wide",page_icon="🏏",initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT/'assets/dashboard.css').read_text(encoding='utf-8')}</style>",unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_dashboard():
    return load_dashboard_data()

@st.cache_resource(show_spinner=False)
def cached_model(report):
    return load_scenario_model(report)

@st.cache_data(show_spinner=False,max_entries=64)
def cached_prediction(a,b,venue,_data,data_hash,model_hash):
    from predict import prediction
    return prediction({"model":cached_model(_data["report"]),"report":_data["report"]},_data["matches"],a,b,venue)

@st.cache_data(show_spinner=False)
def cricket_insights(data_hash):
    from config import PROCESSED
    meta=json.loads((PROCESSED/"cricket_insights.json").read_text(encoding="utf-8"))
    if meta["match_data_sha256"]!=data_hash or meta["cutoff"]!=str(TARGET):
        raise ValueError("Cricket insight data needs to be rebuilt for this match dataset.")
    return (meta,pd.read_csv(PROCESSED/"player_leaders_2026.csv"),
            pd.read_csv(PROCESSED/"venue_context.csv"),pd.read_csv(PROCESSED/"team_innings_record.csv"))

@st.cache_data(show_spinner=False)
def load_context(data_hash):
    from config import PROCESSED
    meta=json.loads((PROCESSED/"match_context.json").read_text())
    if meta["match_data_sha256"]!=data_hash or meta["cutoff"]!=str(TARGET):
        raise ValueError("Match context does not match model history.")
    return pd.read_csv(PROCESSED/"match_context.csv.gz"),pd.read_csv(PROCESSED/"player_battles.csv.gz")

def scenario_stats(context,a,b,ground):
    st.markdown("### Match conditions")
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Toss & innings order**")
            toss=st.selectbox("Toss winner (optional)",["Not known",a,b],key="toss_team")
            decision=st.radio("Decision",["Bat","Field"],horizontal=True,key="toss_decision",disabled=toss=="Not known")
            at=context[context.venue==ground]
            known=at[at.toss_winner.notna()]
            if len(known):
                st.metric("Toss winner also won at this venue",f"{(known.toss_winner==known.winner).mean():.0%}")
                st.caption(f"{len(known)} historical matches with recorded toss.")
            else:
                st.caption("No verified toss records at this venue.")
            if toss!="Not known":
                other=b if toss==a else a
                first,chaser=(toss,other) if decision=="Bat" else (other,toss)
                st.write(f"{first} bats first · {chaser} chases")
                rows=context[(context.toss_winner==toss)&(context.toss_decision==decision.lower())]
                st.caption(f"{toss} won {int((rows.winner==toss).sum())}/{len(rows)} historical matches after winning the toss and choosing {decision.lower()}." if len(rows) else "No historical matches for this toss choice.")
    with right:
        with st.container(border=True):
            st.markdown("**Target / chase explorer**")
            chasing=st.selectbox("Chasing team",[a,b],key="chasing")
            target=st.number_input("Target runs (hypothetical)",min_value=1,max_value=400,value=180,step=5)
            rows=context[(context.chasing==chasing)&(context.target.between(target-10,target+10))]
            st.metric("Historical chase success",f"{(rows.winner==chasing).mean():.0%}" if len(rows) else "No data")
            st.caption(f"{int((rows.winner==chasing).sum())}/{len(rows)} wins chasing targets from {max(1,target-10)} to {target+10} across all venues." if len(rows) else f"No recorded chases within 10 runs of {target}.")
            if 0<len(rows)<10: st.caption("Small sample — interpret cautiously.")
    st.caption("Toss and target selections explore historical results only; they do not change the pre-match model prediction. No pitch report or confirmed XI is assumed.")

def battle_tables(battles,a,b,squads=None):
    st.markdown("### Player battles")
    st.caption("Cricsheet encounters since 2022 (minimum 12 balls). The two December scorecards do not include verified batter–bowler splits.")
    cols=st.columns(2)
    for col,bat,bowl in [(cols[0],a,b),(cols[1],b,a)]:
        with col:
            with st.container(border=True):
                st.markdown(f"**{bat} batters vs {bowl} bowlers**")
                rows=battles[(battles.batting_team==bat)&(battles.bowling_team==bowl)].copy()
                if squads:
                    bat_names={alias:name for name,alias in squads[bat].items() if alias}
                    bowl_names={alias:name for name,alias in squads[bowl].items() if alias}
                    rows=rows[rows.batter.isin(bat_names)&rows.bowler.isin(bowl_names)].copy()
                    rows["batter"]=rows.batter.map(bat_names)
                    rows["bowler"]=rows.bowler.map(bowl_names)
                if rows.empty:
                    st.caption("No qualifying direct player matchups in the archive.")
                    continue
                rows["Strike rate"]=(100*rows.runs/rows.balls).round(1)
                rows=rows.sort_values(["balls","dismissals"],ascending=False).head(8)
                st.dataframe(rows[["batter","bowler","runs","balls","dismissals","Strike rate"]].rename(columns={"batter":"Batter","bowler":"Bowler","runs":"Runs","balls":"Balls","dismissals":"Outs"}),hide_index=True,width="stretch")

def player_tables(players,meta,t,squads=None):
    rows=players[players.team==t].copy()
    if squads:
        names={alias:name for name,alias in squads[t].items() if alias}
        rows=rows[rows.player.isin(names)].copy()
        rows["player"]=rows.player.map(names)
    if rows.empty:
        st.caption(f"No {TARGET.year} ball-by-ball coverage for {t} in Cricsheet.")
        return
    bat=rows[rows.innings>0].sort_values(["runs","balls_faced","player"],ascending=[False,False,True]).head(5)
    bowl=rows[rows.legal_balls>0].sort_values(["wickets","legal_balls","player"],ascending=[False,False,True]).head(5)
    def table(frame,kind):
        html=[]
        if kind=="bat":
            for r in frame.itertuples():
                rate=f"{100*r.runs/r.balls_faced:.1f}" if r.balls_faced else "—"
                html.append(f'<div class="leader-row"><span>{escape(r.player)}</span><strong>{r.runs} runs</strong><small>SR {rate}</small></div>')
        else:
            for r in frame.itertuples():
                economy=f"{6*r.runs_conceded/r.legal_balls:.2f}" if r.legal_balls else "—"
                html.append(f'<div class="leader-row"><span>{escape(r.player)}</span><strong>{r.wickets} wkts</strong><small>Econ {economy}</small></div>')
        st.markdown('<div class="leader-list">'+"".join(html)+'</div>',unsafe_allow_html=True)
    st.markdown(f"**Leading batters · {TARGET.year}**")
    table(bat,"bat")
    st.markdown(f"**Leading bowlers · {TARGET.year}**")
    table(bowl,"bowl")
    count=meta['player_matches_by_team'].get(t,0)
    extra=2 if meta.get("series_supplement") and t in (TEAM_A,TEAM_B) else 0
    st.caption(f"{count+extra} recorded {TARGET.year} T20Is for {t} ({count} Cricsheet"+(f" + {extra} verified scorecards)." if extra else ").")+" Partial coverage.")
    if squads:
        with st.expander("Series squad"):
            st.write(", ".join(squads[t]))
            st.caption("Squad listed on 24 Dec; not confirmed playing XI. Players without available archive statistics are not assigned zeros.")

def batting_order_record(styles,t):
    r=styles[styles.team==t]
    if r.empty:
        st.caption("No standard 20-over innings-order data.")
        return
    v=r.iloc[0]
    def percent(w,n):
        return f"{w/n:.1%}" if n else "—"
    st.markdown(f'<div class="order-grid"><div><span>Batting first win rate</span><strong>{percent(v.bat_first_wins,v.bat_first_matches)}</strong><small>{v.bat_first_wins}/{v.bat_first_matches} wins</small></div><div><span>Chasing win rate</span><strong>{percent(v.chase_wins,v.chase_matches)}</strong><small>{v.chase_wins}/{v.chase_matches} wins</small></div></div>',unsafe_allow_html=True)

def venue_scoring(grounds,ground):
    row=grounds[grounds.venue==ground]
    if row.empty:
        st.caption("No standard 20-over innings data at this ground.")
        return
    v=row.iloc[0]; n=int(v.matches); first=int(v.bat_first_wins); chase=int(v.chase_wins)
    c1,c2,c3=st.columns(3)
    c1.metric("Avg first-innings total",f"{v.first_innings_runs/n:.1f} runs")
    c2.metric("Batting first wins",f"{first/n:.1%}")
    c3.metric("Chasing wins",f"{chase/n:.1%}")
    st.markdown(f'<div class="split-bar"><span class="fill-a" style="width:{100*first/n:.6f}%"></span><span class="fill-b" style="width:{100*chase/n:.6f}%"></span></div>',unsafe_allow_html=True)
    st.caption(f"Sample: {n} standard 20-over recorded matches at this venue. DLS/revised-target and Super Over games excluded; historical innings-order stats are not a toss prediction.")

def wins(rows,team):
    return int((rows.winner==team).sum())

def team_history(matches,team):
    return matches[(matches.team_a==team)|(matches.team_b==team)].sort_values(["date","team_a","team_b","match_id"])

def pair_history(matches,a,b):
    return matches[((matches.team_a==a)&(matches.team_b==b))|((matches.team_a==b)&(matches.team_b==a))].sort_values(["date","team_a","team_b","match_id"])

def recent_html(rows,t):
    return "".join(f'<span class="form-cell {"win" if r.winner==t else "loss"}" title="{escape(str(r.date))} · {escape(r.team_b if r.team_a==t else r.team_a)}">{"W" if r.winner==t else "L"}</span>' for r in rows.itertuples())

def team_card(t,rows,side):
    n=len(rows);w=wins(rows,t);recent=rows.tail(10)
    yr=rows[rows.date.map(lambda d:d.year)==TARGET.year]
    yr_w=wins(yr,t)
    cards=[("Win rate since 2022",f"{w/n:.1%}" if n else "—",f"{w} wins · {n} matches"),("Last 10 matches",f"{wins(recent,t)}/{len(recent)}", "Recorded wins"),
           (f"{TARGET.year} record",f"{yr_w}–{len(yr)-yr_w}", "Wins – losses"),("Last 5 matches",f"{wins(rows.tail(5),t)}/{len(rows.tail(5))}","Recorded wins")]
    tiles="".join(f'<div class="stat-tile"><span>{escape(label)}</span><strong>{escape(value)}</strong><small>{escape(note)}</small></div>' for label,value,note in cards)
    st.markdown(f'<div class="team-panel {side}"><h2>{escape(t)}</h2><div class="stat-grid">{tiles}</div><div class="mini-label">Recent results · oldest to latest</div><div class="form-row">{recent_html(recent,t)}</div></div>',unsafe_allow_html=True)

def figure(fig,height=290,legend=True):
    fig.update_layout(template="plotly_dark",height=height,paper_bgcolor=PANEL,plot_bgcolor=PANEL,
        font=dict(family="Arial, sans-serif",size=13,color=TEXT),margin=dict(l=12,r=18,t=42 if legend else 12,b=30),
        showlegend=legend,legend=dict(orientation="h",yanchor="bottom",y=1.02,x=0,title_text=""),hoverlabel=dict(bgcolor=PANEL,font_color=TEXT))
    fig.update_xaxes(gridcolor=GRID,tickfont=dict(color=MUTED),automargin=True,zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID,tickfont=dict(color=MUTED),automargin=True,zerolinecolor=GRID)
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"modeBarButtonsToRemove":["lasso2d","select2d"],"toImageButtonOptions":{"format":"png","filename":"cricket-decoded-chart","scale":2}})

def h2h_card(pair,a,b):
    n=len(pair);wa=wins(pair,a);wb=wins(pair,b)
    if n:
        st.markdown(f'<div class="split-label"><b class="a-text">{escape(a)} · {wa} wins</b><span>{n} decisive meetings since 2022</span><b class="b-text">{escape(b)} · {wb} wins</b></div><div class="split-bar"><span class="fill-a" style="width:{100*wa/n:.6f}%"></span><span class="fill-b" style="width:{100*wb/n:.6f}%"></span></div><div class="split-label"><strong class="a-text">{wa/n:.1%}</strong><strong class="b-text">{wb/n:.1%}</strong></div>',unsafe_allow_html=True)
        st.markdown("**Latest meetings**")
        tiles=[]
        for r in pair.tail(5).iloc[::-1].itertuples():
            side="a" if r.winner==a else "b"
            tiles.append(f'<div class="meeting {side}"><strong>{escape(r.winner)}</strong><span>{r.date:%d %b %Y}</span><small>{escape(r.venue)}</small></div>')
        st.markdown('<div class="meeting-grid">'+"".join(tiles)+'</div>',unsafe_allow_html=True)
    else:
        st.info("No recorded head-to-head meetings in this dataset.")

def venue_card(matches,ground,a,b,ha,hb):
    at=matches[matches.venue==ground]
    va=ha[ha.venue==ground];vb=hb[hb.venue==ground]
    c1,c2,c3=st.columns(3)
    c1.metric("Recorded T20Is at venue",str(len(at)))
    c2.metric(f"{a} at venue",f"{wins(va,a)}/{len(va)} wins" if len(va) else "No matches")
    c3.metric(f"{b} at venue",f"{wins(vb,b)}/{len(vb)} wins" if len(vb) else "No matches")
    st.caption("Recorded decisive results only. Venue labels can represent a city. Small samples do not establish pitch or chasing advantages.")

def forecast_panel(result):
    a,b=result["team_a"],result["team_b"];p,q=result["probability_a"],result["probability_b"]
    pick=a if p>q else b if q>p else "No clear favourite"
    st.markdown(f'<div class="forecast"><div class="forecast-kicker">MODEL FORECAST</div><h2>Winner pick: {escape(pick)}</h2><div class="forecast-grid"><div><span>{escape(a)}</span><strong class="a-text">{p:.2%}</strong></div><div><span>{escape(b)}</span><strong class="b-text">{q:.2%}</strong></div></div><div class="split-bar"><span class="fill-a" style="width:{p*100:.6f}%"></span><span class="fill-b" style="width:{q*100:.6f}%"></span></div><p>Estimated chances of winning, assuming the match has a winner.</p></div>',unsafe_allow_html=True)

try:
    bundle=cached_dashboard()
except Exception as exc:
    st.error(f"Unable to open verified match data: {exc}")
    st.stop()
matches,report=bundle["matches"],bundle["report"]
try:
    insight_meta,players,venue_data,styles=cricket_insights(report["data_sha256"])
    context,battles=load_context(report["data_sha256"])
    from series_supplement import merge_series,load_series
    players,venue_data,styles,context=merge_series(matches,players,venue_data,styles,context)
    series=load_series()
    insight_meta["series_supplement"]=True
except Exception as exc:
    insight_meta={};players=venue_data=styles=context=battles=series=None
    st.warning(f"Supplemental statistics unavailable: {exc}")
teams=sorted(set(matches.team_a)|set(matches.team_b))
grounds=sorted(set(matches.venue)|{VENUE})
st.markdown('<header class="masthead"><div class="brand">THE CRICKET DECODED</div><h1>T20I Match Predictor</h1><p>Men’s T20 internationals · Recorded results 2022–26</p></header>',unsafe_allow_html=True)
if "selected_fixture" not in st.session_state:
    st.session_state.selected_fixture=DEFAULT
if "prediction_fixture" not in st.session_state:
    st.session_state.prediction_fixture=DEFAULT

sa,sb,sg=st.session_state.selected_fixture
with st.container(border=True):
    st.markdown("### Select your match")
    left,right,venue_col=st.columns([1,1,1])
    with left: a=st.selectbox("Team A",teams,index=teams.index(sa),key="team_a_picker")
    with right: b=st.selectbox("Team B",teams,index=teams.index(sb),key="team_b_picker")
    with venue_col: ground=st.selectbox("Venue",grounds,index=grounds.index(sg),key="venue_picker")
    current=(a,b,ground)
    st.session_state.selected_fixture=current
    if current==DEFAULT: st.caption(f"3rd men's T20I · {TARGET:%d %B %Y} · 7:00 PM IST · Maharashtra Cricket Association Stadium, Pune")
    else: st.caption(f"Hypothetical match-up · {TARGET:%d %B %Y}")
    if a!=b:
        if st.button("Predict match winner",type="primary",width="stretch"):
            st.session_state.prediction_fixture=current
    else: st.warning("Select two different teams to compare and predict.")
if a!=b:
    if current==st.session_state.prediction_fixture or current==DEFAULT:
        try:
            if current==DEFAULT: result=bundle["forecast"]
            else:
                with st.spinner("Calculating match forecast…"):
                    result=cached_prediction(a,b,ground,bundle,report["data_sha256"],report.get("native_model_sha256",report["selected_model"]))
            forecast_panel(result)
        except Exception as exc:
            st.error(f"Unable to predict this match: {exc}")
    else: st.info("Selections changed. Select Predict match winner for the new match-up.")
    squads=series["squads"] if series and {a,b}=={TEAM_A,TEAM_B} else None
    st.markdown("### Team comparison")
    if squads:
        st.caption("Player leaders filtered to the published series squads (24 Dec 2026); not a confirmed XI.")
    ha,hb=team_history(matches,a),team_history(matches,b)
    left,right=st.columns(2,gap="medium")
    for col,t,h,side in [(left,a,ha,"accent-a"),(right,b,hb,"accent-b")]:
        with col:
            team_card(t,h,side)
            if styles is not None:
                with st.container(border=True):
                    batting_order_record(styles,t)
                    player_tables(players,insight_meta,t,squads)
    st.markdown("### Venue & head-to-head")
    with st.container(border=True):
        venue_card(matches,ground,a,b,ha,hb)
        if venue_data is not None: venue_scoring(venue_data,ground)
    with st.container(border=True):
        h2h_card(pair_history(matches,a,b),a,b)
    if context is not None:
        scenario_stats(context,a,b,ground)
        battle_tables(battles,a,b,squads)

st.divider()
st.caption(f"Data: {report['match_count']:,} decisive men's T20Is · 2022 to {report['max_date']} · Cricsheet, BCCI and Cricbuzz. Coverage is not exhaustive.")
with st.expander("Methodology and data"):
    st.write("The model compares team strength, recent form, previous meetings, venue experience and rest between games. It learns from older results and is tested on later games. All data is from before 27 December 2026. No match-day result is used.")
    st.caption("ESPNcricinfo was inaccessible during data collection. No toss, playing XI, player-level, pitch or innings data enters this model.")
    if insight_meta:
        st.write(f"Descriptive stats: {insight_meta['player_matches']} Cricsheet matches in {TARGET.year}, plus two verified December scorecards. Venue and innings-order records include {int(venue_data.matches.sum()):,} standard 20-over matches. Direct player battles remain Cricsheet-only. Afghanistan ball-by-ball records are withheld, and other coverage gaps remain. Player strike rates use recorded balls faced; bowling economy uses legal balls.")
        st.markdown("[Cricsheet archive](https://cricsheet.org/downloads/) · [22 December scorecard](https://www.cricbuzz.com/live-cricket-scorecard/151646/sri-lanka-tour-of-india-2026-1st-t20i) · [24 December scorecard](https://www.cricbuzz.com/live-cricket-scorecard/151657/sri-lanka-tour-of-india-2026-2nd-t20i)")
        st.download_button("Download player statistics",players.to_csv(index=False),"player_leaders_2026.csv","text/csv")
        st.download_button("Download venue statistics",venue_data.to_csv(index=False),"venue_context.csv","text/csv")
    st.download_button("Download historical results",matches.to_csv(index=False),"matches.csv","text/csv")
    st.markdown("**Model evaluation**")
    st.dataframe(bundle["metrics"],hide_index=True,width="stretch")
    st.download_button("Download evaluation metrics",bundle["metrics"].to_csv(index=False),"metrics.csv","text/csv")
    for message in report["warnings"]: st.caption(message)
