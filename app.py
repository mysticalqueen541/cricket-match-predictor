"""The Cricket Decoded: T20I match centre, based only on recorded results."""
from html import escape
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
def ratings_table(_matches,data_hash):
    """Use exactly the same pre-match rating logic as the trained model."""
    from features import build_features
    _,state=build_features(_matches,before=TARGET)
    records=[]
    for team in sorted(state.experience):
        rows=team_history(_matches,team)
        count=len(rows); won=wins(rows,team)
        records.append({"Team":team,"Rating":float(state.elo[team]),"Matches":count,"Wins":won,"Losses":count-won,"Win rate":won/count})
    return pd.DataFrame(records).sort_values(["Rating","Team"],ascending=[False,True]).reset_index(drop=True)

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
    cards=[("T20I win rate",f"{w/n:.1%}" if n else "—",f"{w} wins · {n} matches"),("Last 10 matches",f"{wins(recent,t)}/{len(recent)}", "Recorded wins"),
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
        st.markdown(f'<div class="split-label"><b class="a-text">{escape(a)} · {wa} wins</b><span>{n} completed meetings</span><b class="b-text">{escape(b)} · {wb} wins</b></div><div class="split-bar"><span class="fill-a" style="width:{100*wa/n:.6f}%"></span><span class="fill-b" style="width:{100*wb/n:.6f}%"></span></div><div class="split-label"><strong class="a-text">{wa/n:.1%}</strong><strong class="b-text">{wb/n:.1%}</strong></div>',unsafe_allow_html=True)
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

def annual_chart(ha,hb,a,b):
    import plotly.graph_objects as go
    fig=go.Figure()
    years=range(2022,TARGET.year+1)
    for rows,t,color in [(ha,a,A_COLOR),(hb,b,B_COLOR)]:
        parts=[rows[rows.date.map(lambda d:d.year)==y] for y in years]
        rates=[100*wins(r,t)/len(r) if len(r) else None for r in parts]
        counts=[f"{wins(r,t)}/{len(r)} wins" for r in parts]
        fig.add_bar(name=t,x=[str(y) for y in years],y=rates,marker_color=color,text=[f"{v:.0f}%" if v is not None else "" for v in rates],textposition="outside",cliponaxis=False,customdata=counts,hovertemplate="%{x}: %{customdata}<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0,112],ticksuffix="%",dtick=25)
    figure(fig,310)

def trend_chart(ha,hb,a,b):
    import plotly.graph_objects as go
    fig=go.Figure()
    for rows,t,color in [(ha,a,A_COLOR),(hb,b,B_COLOR)]:
        values=(rows.winner==t).astype(int).rolling(10,min_periods=10).mean()*100
        plot=rows.assign(rate=values).dropna(subset=["rate"]).tail(25)
        fig.add_scatter(name=t,x=plot.date.tolist(),y=plot.rate.tolist(),mode="lines+markers",line=dict(color=color,width=3),marker=dict(size=5),hovertemplate="%{x|%d %b %Y} · %{y:.0f}%<extra>%{fullData.name}</extra>")
    fig.update_yaxes(range=[0,100],dtick=25,ticksuffix="%")
    figure(fig,300)

def rating_chart(table,top_n):
    import plotly.graph_objects as go
    top=table.head(top_n).iloc[::-1]
    fig=go.Figure(go.Bar(x=top.Rating.tolist(),y=top.Team.tolist(),orientation="h",marker_color=A_COLOR,text=[f"{n:.0f}" for n in top.Rating],textposition="outside",cliponaxis=False,customdata=top.Matches.tolist(),hovertemplate="%{y}: %{x:.0f} rating · %{customdata} matches<extra></extra>"))
    fig.update_xaxes(range=[0,max(top.Rating)*1.14],title="Historical strength rating")
    figure(fig,max(320,top_n*26),False)

try:
    bundle=cached_dashboard()
except Exception as exc:
    st.error(f"Unable to open verified match data: {exc}")
    st.stop()
matches,report=bundle["matches"],bundle["report"]
teams=sorted(set(matches.team_a)|set(matches.team_b))
grounds=sorted(set(matches.venue)|{VENUE})
st.markdown('<header class="masthead"><div class="brand">THE CRICKET DECODED</div><h1>T20I Match Centre</h1><p>Match predictions and cricket statistics from historical results.</p></header>',unsafe_allow_html=True)
page=st.radio("Navigation",["Match predictor","Team ratings","Match records"],horizontal=True,label_visibility="collapsed")
if "selected_fixture" not in st.session_state:
    st.session_state.selected_fixture=DEFAULT
if "prediction_fixture" not in st.session_state:
    st.session_state.prediction_fixture=DEFAULT

if page=="Match predictor":
    sa,sb,sg=st.session_state.selected_fixture
    st.markdown("### Choose your match")
    left,right=st.columns(2,gap="medium")
    with left:
        a=st.selectbox("Team A",teams,index=teams.index(sa),key="team_a_picker")
        ha=team_history(matches,a)
        team_card(a,ha,"accent-a")
    with right:
        b=st.selectbox("Team B",teams,index=teams.index(sb),key="team_b_picker")
        hb=team_history(matches,b)
        team_card(b,hb,"accent-b")
    with st.container(border=True):
        ground=st.selectbox("Match venue",grounds,index=grounds.index(sg),key="venue_picker")
        venue_card(matches,ground,a,b,ha,hb)
    st.session_state.selected_fixture=(a,b,ground)
    current=(a,b,ground)
    if a==b:
        st.warning("Select two different teams to compare and predict.")
    else:
        if current==DEFAULT:
            st.caption(f"3rd men's T20I · {TARGET:%d %B %Y} · Pune")
        else:
            st.caption(f"Hypothetical match-up · {TARGET:%d %B %Y}")
        with st.container(border=True):
            st.markdown("### Head-to-head")
            h2h_card(pair_history(matches,a,b),a,b)
        if st.button("Predict match winner",type="primary",width="stretch"):
            st.session_state.prediction_fixture=current
        if current==st.session_state.prediction_fixture or current==DEFAULT:
            try:
                if current==DEFAULT:
                    result=bundle["forecast"]
                else:
                    with st.spinner("Calculating match forecast…"):
                        result=cached_prediction(a,b,ground,bundle,report["data_sha256"],report.get("native_model_sha256",report["selected_model"]))
                forecast_panel(result)
            except Exception as exc:
                st.error(f"Unable to predict this match: {exc}")
        else:
            st.info("Selections changed. Select Predict match winner for the new match-up.")
        with st.expander("How is the winner predicted?"):
            st.write("The model compares team strength, recent form, previous meetings, experience at the venue and rest between games. It learns from old results and is tested on later matches.")
            st.caption("The model does not use confirmed XIs, player statistics, toss, innings scores, pitch reports or weather. Estimates are not guaranteed results.")

elif page=="Team ratings":
    st.header("T20I team strength")
    st.caption("Model-based ratings as of the pre-match cutoff. This is not the official ICC ranking.")
    with st.spinner("Calculating ratings from historical results…"):
        table=ratings_table(matches,report["data_sha256"])
    min_matches=st.selectbox("Minimum recorded matches",[1,10,20,30,50],index=2)
    filtered=table[table.Matches>=min_matches].reset_index(drop=True)
    filtered.insert(0,"Rank",range(1,len(filtered)+1))
    if len(filtered):
        top_n=min(15,len(filtered))
        with st.container(border=True):
            st.markdown(f"**Top {top_n} teams by model rating**")
            rating_chart(filtered,top_n)
        display=filtered.copy();display.Rating=display.Rating.round(0).astype(int)
        st.dataframe(display,hide_index=True,width="stretch",column_config={"Win rate":st.column_config.NumberColumn(format="percent")})
        st.caption("All teams start at 1500; beating stronger opponents earns more points. Ratings are derived from the same history used by the predictor.")
    else:
        st.info("No teams meet the selected match-count filter.")

else:
    a,b,ground=st.session_state.selected_fixture
    if a==b:
        st.warning("Select two different teams on Match predictor first.")
    else:
        ha=team_history(matches,a);hb=team_history(matches,b);pair=pair_history(matches,a,b)
        st.header(f"{a} vs {b} · match records")
        c1,c2=st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("**Win rate by year**")
                annual_chart(ha,hb,a,b)
        with c2:
            with st.container(border=True):
                st.markdown("**Recent form trend**")
                trend_chart(ha,hb,a,b)
                st.caption("Win rate over each team's previous 10 decisive matches.")
        st.subheader("Head-to-head history")
        st.dataframe(pair[["date","winner","venue"]].iloc[::-1].rename(columns={"date":"Date","winner":"Winner","venue":"Venue"}),hide_index=True,width="stretch")
        st.subheader("Recent team results")
        l,r=st.columns(2)
        for col,t,rows in [(l,a,ha),(r,b,hb)]:
            with col:
                st.markdown(f"**{t} · last 10**")
                data=rows.tail(10).copy()
                data["Opponent"]=data.apply(lambda item:item.team_b if item.team_a==t else item.team_a,axis=1)
                data["Result"]=data.winner.map(lambda w:"Won" if w==t else "Lost")
                st.dataframe(data[["date","Opponent","Result"]].iloc[::-1].rename(columns={"date":"Date"}),hide_index=True,width="stretch")

st.divider()
st.caption(f"Data: {report['match_count']:,} decisive men's T20Is · 2022 to {report['max_date']} · Cricsheet, BCCI and Cricbuzz. Coverage is not exhaustive.")
with st.expander("Methodology and data"):
    st.write("We use results recorded before the chosen match date. Older games train the model and later games test it. The best validation model produces the forecast. No match-day result is used.")
    st.caption("ESPNcricinfo was inaccessible during data collection. No toss, playing XI, player-level, pitch or innings data enters this model.")
    st.download_button("Download historical results",matches.to_csv(index=False),"matches.csv","text/csv")
    st.markdown("**Model evaluation**")
    st.dataframe(bundle["metrics"],hide_index=True,width="stretch")
    st.download_button("Download evaluation metrics",bundle["metrics"].to_csv(index=False),"metrics.csv","text/csv")
    for message in report["warnings"]: st.caption(message)
