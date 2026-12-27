"""The Cricket Decoded — match analysis and prediction."""
from html import escape
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import streamlit as st
from config import ROOT, TARGET, TEAM_A, TEAM_B, VENUE
from dashboard_data import load_dashboard_data, load_scenario_model

BLUE, GOLD, TEXT, MUTED, GRID, GREEN, RED = "#64A9FF", "#FFCF66", "#F2F7FF", "#B5C7DF", "#304C68", "#60D9AC", "#FF9AAF"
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

def wins(rows,team):
    return int((rows.winner==team).sum())

def match_stats(matches,a,b,ground):
    m=matches.sort_values(["date","team_a","team_b","match_id"])
    hist={t:m[(m.team_a==t)|(m.team_b==t)] for t in (a,b)}
    pair=m[((m.team_a==a)&(m.team_b==b))|((m.team_a==b)&(m.team_b==a))]
    return hist,pair,{t:hist[t][hist[t].venue==ground] for t in (a,b)}

try:
    bundle=cached_dashboard()
except Exception as exc:
    st.error(f"Unable to open the saved match data: {exc}")
    st.stop()
matches,report=bundle["matches"],bundle["report"]
teams=sorted(set(matches.team_a)|set(matches.team_b))
with st.sidebar:
    st.title("Match predictor")
    a=st.selectbox("Team A",teams,index=teams.index(TEAM_A))
    options=[t for t in teams if t!=a]
    b=st.selectbox("Team B",options,index=options.index(TEAM_B) if TEAM_B in options else 0)
    grounds=sorted(set(matches.venue)|{VENUE})
    ground=st.selectbox("Venue",grounds,index=grounds.index(VENUE))
    st.caption("Other selections are hypothetical match-ups, not scheduled fixtures.")
    st.divider()
    st.caption(f"Historical results · {report['match_count']:,} matches · through {report['max_date']} (coverage may be incomplete).")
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

subtitle=f"3rd men's T20I · {TARGET:%d %B %Y} · Maharashtra Cricket Association Stadium, Pune" if default else f"Hypothetical match-up · {TARGET:%d %B %Y} · {escape(ground)}"
st.markdown(f'<div class="hero"><div class="brand">The Cricket Decoded</div><h1>{escape(a)} vs {escape(b)}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)
section=st.radio("Page",["Match prediction","Match stats","How it works"],horizontal=True,label_visibility="collapsed")
hist,pair,venue=match_stats(matches,a,b,ground)
recent={t:hist[t].tail(10) for t in (a,b)}
h2h=pair.tail(10)
p=result["probability_a"];q=result["probability_b"]

def chart(fig,height=300,legend=True):
    fig.update_layout(template="plotly_dark",height=height,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif",size=13,color=TEXT),margin=dict(l=10,r=16,t=42 if legend else 12,b=30),
        showlegend=legend,legend=dict(orientation="h",y=1.08,x=0,font=dict(color=TEXT),title_text=""),
        hoverlabel=dict(bgcolor="#102641",font_color=TEXT))
    fig.update_xaxes(gridcolor=GRID,zerolinecolor=GRID,tickfont=dict(color=MUTED),automargin=True)
    fig.update_yaxes(gridcolor=GRID,zerolinecolor=GRID,tickfont=dict(color=MUTED),automargin=True)
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"modeBarButtonsToRemove":["lasso2d","select2d"],"toImageButtonOptions":{"format":"png","filename":"cricket-decoded-chart","scale":2}})

def form_strip(t,rows):
    st.markdown(f"**{t} · {wins(rows,t)}/{len(rows)} wins**")
    pills="".join(f'<span class="form-pill form-{"win" if r.winner==t else "loss"}">{"W" if r.winner==t else "L"}</span>' for r in rows.itertuples())
    st.markdown(f'<div class="form-strip">{pills}</div>',unsafe_allow_html=True)

def grouped_form():
    import plotly.graph_objects as go
    fig=go.Figure()
    windows=[5,10,None];labels=["Last 5","Last 10","Since 2022"]
    for t,color in [(a,BLUE),(b,GOLD)]:
        subsets=[hist[t].tail(n) if n else hist[t] for n in windows]
        vals=[100*wins(r,t)/len(r) if len(r) else None for r in subsets]
        counts=[f"{wins(r,t)}/{len(r)}" if len(r) else "No matches" for r in subsets]
        fig.add_bar(name=t,x=labels,y=vals,marker_color=color,text=[f"{v:.0f}%" if v is not None else "" for v in vals],textposition="outside",cliponaxis=False,customdata=counts,hovertemplate="%{x}<br>%{customdata} wins (%{y:.1f}%)<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group",bargap=.35,margin=dict(t=30))
    fig.update_yaxes(range=[0,112],ticksuffix="%",dtick=25)
    chart(fig,290)

def donut(rows):
    import plotly.graph_objects as go
    count=len(rows)
    if not count:
        st.info("No meetings recorded in this dataset.")
        return
    fig=go.Figure(go.Pie(labels=[a,b],values=[wins(rows,a),wins(rows,b)],hole=.66,sort=False,marker=dict(colors=[BLUE,GOLD],line=dict(color="#102641",width=3)),textinfo="label+value",textposition="inside",insidetextfont=dict(color="#08172C",size=14),hovertemplate="%{label}: %{value} wins<extra></extra>"))
    fig.add_annotation(x=.5,y=.5,text=f"<b>{count}</b><br>matches",showarrow=False,font=dict(size=18,color=TEXT))
    chart(fig,290,False)

def record_bars(rows):
    import plotly.graph_objects as go
    w=[wins(rows[t],t) for t in (a,b)]
    l=[len(rows[t])-wins(rows[t],t) for t in (a,b)]
    fig=go.Figure()
    fig.add_bar(y=[a,b],x=w,name="Wins",marker_color=GREEN,orientation="h",text=w,textposition="auto",insidetextfont=dict(color="#08172C"))
    fig.add_bar(y=[a,b],x=l,name="Losses",marker_color=RED,orientation="h",text=l,textposition="auto",insidetextfont=dict(color="#08172C"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(rangemode="tozero",title="Matches")
    chart(fig,220)

def yearly_win_rate():
    import plotly.graph_objects as go
    fig=go.Figure()
    years=range(2022,TARGET.year+1)
    for t,color in [(a,BLUE),(b,GOLD)]:
        vals=[];labels=[];counts=[]
        for yr in years:
            rows=hist[t][hist[t].date.map(lambda d:d.year)==yr]
            n=len(rows);w=wins(rows,t)
            vals.append(100*w/n if n else None);labels.append(f"{w}/{n}" if n else "No data");counts.append(n)
        fig.add_bar(name=t,x=[str(y) for y in years],y=vals,marker_color=color,text=[f"{v:.0f}%" if v is not None else "" for v in vals],textposition="outside",cliponaxis=False,customdata=labels,hovertemplate="%{x} · %{customdata} wins<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0,112],dtick=25,ticksuffix="%")
    chart(fig,310)

def trend():
    import plotly.graph_objects as go
    fig=go.Figure()
    for t,color in [(a,BLUE),(b,GOLD)]:
        rows=hist[t].copy()
        rows["Win rate"]=(rows.winner==t).astype(int).rolling(10,min_periods=10).mean()*100
        rows=rows.tail(25).dropna(subset=["Win rate"])
        fig.add_scatter(name=t,x=rows.date,y=rows["Win rate"],mode="lines+markers",line=dict(color=color,width=3),marker=dict(size=6),hovertemplate="%{x|%d %b %Y}: %{y:.0f}%<extra>%{fullData.name}</extra>")
    fig.update_yaxes(range=[0,100],dtick=25,ticksuffix="%")
    chart(fig,310)

def h2h_years():
    import plotly.graph_objects as go
    fig=go.Figure()
    years=sorted(set(d.year for d in pair.date))
    for t,color in [(a,BLUE),(b,GOLD)]:
        counts=[wins(pair[pair.date.map(lambda d:d.year)==y],t) for y in years]
        fig.add_bar(name=t,x=[str(y) for y in years],y=counts,text=[str(n) if n else "" for n in counts],marker_color=color,textposition="inside",insidetextfont=dict(color="#08172C"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(dtick=1,rangemode="tozero",title="Wins")
    chart(fig,280)

if section=="Match prediction":
    pick=a if p>q else b if q>p else "No clear favourite"
    st.subheader(f"Winner pick: {pick}")
    st.markdown(f'<div class="score-grid"><div class="score-team a"><div class="team">{escape(a)}</div><div class="p">{p:.2%}</div><div class="sub">Chance of winning</div></div><div class="score-team b"><div class="team">{escape(b)}</div><div class="p">{q:.2%}</div><div class="sub">Chance of winning</div></div></div><div class="probbar"><div class="first" style="width:{p*100}%"></div><div class="second" style="width:{q*100}%"></div></div>',unsafe_allow_html=True)
    st.caption("Pre-match estimate assuming a decisive result, not a guarantee.")
    st.subheader("Recent form & head-to-head")
    left,right=st.columns([1,1])
    with left:
        with st.container(border=True):
            st.markdown("**Win rates compared**")
            grouped_form()
            st.caption("Last 5, last 10 and all recorded decisive matches.")
    with right:
        with st.container(border=True):
            st.markdown("**Head-to-head · last 10 meetings**")
            donut(h2h)
            st.caption("Wins in their most recent recorded meetings.")
    with st.container(border=True):
        st.markdown("**Recent results · last 10 matches**")
        for col,t in zip(st.columns(2),(a,b)):
            with col: form_strip(t,recent[t])
        st.caption("Oldest → latest · W = win · L = loss")
    st.subheader("Venue record")
    c1,c2=st.columns(2)
    for col,t in zip([c1,c2],(a,b)):
        col.metric(t,f"{wins(venue[t],t)} wins / {len(venue[t])} matches")
    st.caption(f"Recorded T20Is at {ground}. A small number of matches is not enough to judge venue advantage reliably.")

elif section=="Match stats":
    st.subheader("Team performance")
    for col,t in zip(st.columns(2),(a,b)):
        with col:
            n=len(hist[t]);w=wins(hist[t],t)
            st.metric(f"{t} · win rate since 2022",f"{w/n:.1%}" if n else "No data",help=f"{w} wins in {n} recorded matches")
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Wins and losses since 2022**")
            record_bars(hist)
    with right:
        with st.container(border=True):
            st.markdown(f"**Wins and losses at {ground}**")
            record_bars(venue)
    st.caption("Venue counts may be small and do not measure pitch conditions.")
    with st.container(border=True):
        st.markdown("**Win rate by year**")
        yearly_win_rate()
        st.caption("Hover for wins and matches played. 2026 is limited to the pre-match dataset.")
    with st.container(border=True):
        st.markdown("**Recent form trend**")
        trend()
        st.caption("Each point shows the win rate across the 10 matches ending on that date; up to 25 recent points per team.")
    if len(pair):
        with st.container(border=True):
            st.markdown("**Head-to-head wins by year**")
            h2h_years()
    st.subheader("Match results")
    c1,c2=st.columns(2)
    for col,t in zip([c1,c2],(a,b)):
        with col:
            st.markdown(f"**{t} — last 10**")
            rows=recent[t].copy()
            rows["Opponent"]=rows.apply(lambda r:r.team_b if r.team_a==t else r.team_a,axis=1)
            rows["Result"]=rows.winner.map(lambda w:"Won" if w==t else "Lost")
            st.dataframe(rows[["date","Opponent","Result"]].iloc[::-1].rename(columns={"date":"Date"}),hide_index=True,width="stretch")
    with st.expander("All head-to-head results"):
        st.dataframe(pair[["date","winner","venue"]].iloc[::-1].rename(columns={"date":"Date","winner":"Winner","venue":"Venue"}),hide_index=True,width="stretch")

else:
    st.subheader("How the prediction works")
    for title,body in [
        ("1. Collect real match results","Use men's T20I results from 2022 onwards, before the match date. Exclude matches without a winner."),
        ("2. Compare the teams","Check recent wins, previous meetings, team strength, playing experience, venue records and rest days."),
        ("3. Test against later matches","Train with earlier results and check predictions on later games, without using future scores."),
        ("4. Predict today's winner","The best model on the validation matches estimates each team's chance of winning.")]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)
    st.subheader("Data & limitations")
    c1,c2=st.columns(2)
    c1.metric("Historical matches",f"{report['match_count']:,}")
    c2.metric("Last result in dataset",str(report["max_date"]))
    st.caption("Sources: Cricsheet, BCCI scorecards and Cricbuzz (Afghanistan supplement). ESPNcricinfo was not accessible; coverage is not exhaustive.")
    st.write("No playing XI, toss, pitch, weather, runs or wickets are used. This is a team-result forecast, not a guaranteed result.")
    with st.expander("Technical details & data downloads"):
        st.markdown("Logistic Regression, Random Forest and XGBoost were compared using chronological evaluation. XGBoost was chosen using validation log loss.")
        st.dataframe(bundle["metrics"],hide_index=True,width="stretch")
        st.download_button("Download evaluation CSV",bundle["metrics"].to_csv(index=False),"metrics.csv","text/csv")
        st.download_button("Download match results CSV",matches.to_csv(index=False),"matches.csv","text/csv")
        for warning in report["warnings"]: st.caption(warning)
