"""The Cricket Decoded — match analysis and prediction."""
from html import escape
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import streamlit as st
from config import ROOT, TARGET, TEAM_A, TEAM_B, VENUE
from dashboard_data import load_dashboard_data, load_scenario_model

BLUE, GOLD, TEXT, MUTED, GRID, GREEN, RED = "#54B8FF", "#FFD166", "#F2F7FF", "#B5C7DF", "#294663", "#55E0B0", "#FF8BA7"
st.set_page_config(page_title="The Cricket Decoded | T20I Predictor",layout="wide",page_icon="🏏",initial_sidebar_state="collapsed")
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
grounds=sorted(set(matches.venue)|{VENUE})
st.markdown('<div class="hero"><div class="brand">THE CRICKET DECODED</div><h1>T20I Match Preview</h1><p>Pre-match prediction · Team form · Head-to-head · Venue records</p></div>',unsafe_allow_html=True)
section=st.radio("Page",["Match prediction","Match stats","How it works"],horizontal=True,label_visibility="collapsed")
if "active_fixture" not in st.session_state:
    st.session_state.active_fixture=(TEAM_A,TEAM_B,VENUE)
if section=="Match prediction":
    active=st.session_state.active_fixture
    with st.form("match_setup",border=True):
        st.markdown("### Match setup")
        col1,col2,col3=st.columns([1,1,1.2])
        with col1:
            sel_a=st.selectbox("Team A",teams,index=teams.index(active[0]),key="setup_a")
        with col2:
            sel_b=st.selectbox("Team B",teams,index=teams.index(active[1]),key="setup_b")
        with col3:
            sel_ground=st.selectbox("Venue",grounds,index=grounds.index(active[2]),key="setup_venue")
        submitted=st.form_submit_button("Generate match prediction",type="primary",width="stretch")
        st.caption(f"Historical cutoff: {report['max_date']} · Fixture date: {TARGET:%d %B %Y} · Other match-ups are hypothetical.")
    if submitted:
        if sel_a==sel_b:
            st.warning("Choose two different teams. The previous prediction remains displayed.")
        else:
            st.session_state.active_fixture=(sel_a,sel_b,sel_ground)
a,b,ground=st.session_state.active_fixture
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
st.markdown(f'<div class="match-title"><div><h2>{escape(a)} <span>vs</span> {escape(b)}</h2><p>{subtitle}</p></div><span class="match-type">{"PRE-MATCH" if default else "SCENARIO"}</span></div>',unsafe_allow_html=True)
hist,pair,venue=match_stats(matches,a,b,ground)
recent={t:hist[t].tail(10) for t in (a,b)}
h2h=pair.tail(10)
p=result["probability_a"];q=result["probability_b"]

def chart(fig,height=300,legend=True):
    fig.update_layout(template="plotly_dark",height=height,paper_bgcolor="#102641",plot_bgcolor="#102641",
        font=dict(family="Arial, sans-serif",size=13,color=TEXT),margin=dict(l=12,r=20,t=45 if legend else 12,b=32),
        showlegend=legend,legend=dict(orientation="h",yanchor="bottom",y=1.02,x=0,font=dict(color=TEXT),title_text=""),
        hoverlabel=dict(bgcolor="#102641",font_color=TEXT))
    fig.update_xaxes(gridcolor=GRID,zerolinecolor=GRID,tickfont=dict(color=MUTED),automargin=True)
    fig.update_yaxes(gridcolor=GRID,zerolinecolor=GRID,tickfont=dict(color=MUTED),automargin=True)
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"modeBarButtonsToRemove":["lasso2d","select2d"],"toImageButtonOptions":{"format":"png","filename":"cricket-decoded-chart","scale":2}})

def form_strip(t,rows):
    st.markdown(f"**{t} · {wins(rows,t)}/{len(rows)} wins**")
    pills="".join(f'<span class="form-pill form-{"win" if r.winner==t else "loss"}">{"W" if r.winner==t else "L"}</span>' for r in rows.itertuples())
    st.markdown(f'<div class="form-strip">{pills}</div>',unsafe_allow_html=True)

def grouped_form():
    """Dumbbell comparisons keep the two teams on one common percentage scale."""
    import plotly.graph_objects as go
    labels=["Since 2022","Last 10","Last 5"]
    windows=[None,10,5]
    points={}
    for t in (a,b):
        subsets=[hist[t].tail(n) if n else hist[t] for n in windows]
        points[t]=[(100*wins(r,t)/len(r) if len(r) else None,f"{wins(r,t)}/{len(r)} wins") for r in subsets]
    fig=go.Figure()
    for i,label in enumerate(labels):
        av,bv=points[a][i][0],points[b][i][0]
        if av is not None and bv is not None:
            fig.add_scatter(x=[av,bv],y=[label,label],mode="lines",line=dict(color="#647D9C",width=3),showlegend=False,hoverinfo="skip")
    for t,color,symbol in [(a,BLUE,"circle"),(b,GOLD,"diamond")]:
        vals=[v for v,_ in points[t]]
        fig.add_scatter(name=t,x=vals,y=labels,mode="markers+text",marker=dict(size=15,color=color,symbol=symbol,line=dict(color="#102641",width=2)),
                        text=[f"{v:.0f}%" if v is not None else "" for v in vals],textposition="top center" if t==a else "bottom center",textfont=dict(color=color,size=13),customdata=[n for _,n in points[t]],hovertemplate="%{y}: %{customdata} (%{x:.1f}%)<extra>%{fullData.name}</extra>")
    fig.update_xaxes(range=[-4,104],tickvals=[0,25,50,75,100],ticksuffix="%")
    fig.update_yaxes(categoryorder="array",categoryarray=labels,showgrid=False)
    chart(fig,285)

def result_heatmap():
    """Two rows of actual matches, aligned by match recency (not calendar date)."""
    import plotly.graph_objects as go
    z=[]; labels=[]; hover=[]
    for t in (a,b):
        rows=recent[t]; pad=10-len(rows)
        z.append([None]*pad+[1 if r.winner==t else 0 for r in rows.itertuples()])
        labels.append([""]*pad+["W" if r.winner==t else "L" for r in rows.itertuples()])
        hover.append(["No result"]*pad+[f"{r.date:%d %b %Y}<br>{escape(t)} vs {escape(r.team_b if r.team_a==t else r.team_a)}<br>{'Won' if r.winner==t else 'Lost'} · {escape(r.venue)}" for r in rows.itertuples()])
    fig=go.Figure(go.Heatmap(z=z,x=list(range(1,11)),y=[a,b],text=labels,texttemplate="%{text}",textfont=dict(size=17,color="#08172C"),customdata=hover,hovertemplate="%{customdata}<extra></extra>",colorscale=[[0,RED],[.49,RED],[.5,GREEN],[1,GREEN]],zmin=0,zmax=1,showscale=False,xgap=7,ygap=8,hoverongaps=False))
    fig.update_xaxes(tickmode="array",tickvals=list(range(1,11)),ticktext=["Oldest"]+[""]*8+["Latest"],showgrid=False,zeroline=False)
    fig.update_yaxes(autorange="reversed",showgrid=False)
    chart(fig,175,False)

def opponents_chart():
    """Compare against the same opponents, using real sample sizes."""
    import plotly.graph_objects as go
    def summary(t):
        r=hist[t].copy()
        r["opponent"]=r.apply(lambda m:m.team_b if m.team_a==t else m.team_a,axis=1)
        r["win"]=(r.winner==t).astype(int)
        return r.groupby("opponent").win.agg(["sum","count"])
    aa,bb=summary(a),summary(b)
    common=sorted((set(aa.index)&set(bb.index))-{a,b})
    common=[o for o in common if aa.loc[o,"count"]>=3 and bb.loc[o,"count"]>=3]
    common=sorted(common,key=lambda o:(-(aa.loc[o,"count"]+bb.loc[o,"count"]),o))[:8]
    if not common:
        st.info("No common opponent has at least three recorded matches against both teams.")
        return
    common=common[::-1]; fig=go.Figure()
    for t,color,table,symbol in [(a,BLUE,aa,"circle"),(b,GOLD,bb,"diamond")]:
        values=[100*table.loc[o,"sum"]/table.loc[o,"count"] for o in common]
        counts=[f"{int(table.loc[o,'sum'])}/{int(table.loc[o,'count'])} wins" for o in common]
        fig.add_scatter(name=t,x=values,y=common,mode="markers",marker=dict(size=15,color=color,symbol=symbol,line=dict(color="#102641",width=1.5)),customdata=counts,hovertemplate="%{y}: %{customdata} (%{x:.1f}%)<extra>%{fullData.name}</extra>")
    fig.update_xaxes(range=[-3,103],ticksuffix="%",tickvals=[0,25,50,75,100])
    fig.update_yaxes(showgrid=True,categoryorder="array",categoryarray=common)
    chart(fig,330)

def last_meetings():
    import plotly.graph_objects as go
    rows=pair.tail(12)
    if not len(rows):
        st.info("No recorded meetings.")
        return
    idx=list(range(1,len(rows)+1))
    fig=go.Figure(go.Scatter(x=idx,y=[1]*len(rows),mode="markers+text",marker=dict(size=18,color=[BLUE if r.winner==a else GOLD for r in rows.itertuples()],line=dict(color="#102641",width=2)),text=[r.date.strftime("%d %b<br>%Y") if i in (0,len(rows)-1) else "" for i,r in enumerate(rows.itertuples())],textposition="bottom center",textfont=dict(size=10,color=MUTED),
    customdata=[[r.winner,r.venue,r.date.strftime("%d %b %Y")] for r in rows.itertuples()],hovertemplate="%{customdata[2]}<br>Winner: %{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
    fig.update_xaxes(range=[0,len(rows)+1],showticklabels=False,showgrid=False,zeroline=False)
    fig.update_yaxes(range=[.3,1.5],visible=False)
    chart(fig,150,False)

def donut(rows):
    import plotly.graph_objects as go
    count=len(rows)
    if not count:
        st.info("No meetings recorded in this dataset.")
        return
    fig=go.Figure(go.Pie(labels=[a,b],values=[wins(rows,a),wins(rows,b)],hole=.66,sort=False,marker=dict(colors=[BLUE,GOLD],line=dict(color="#102641",width=3)),textinfo="value",textposition="inside",insidetextfont=dict(color="#08172C",size=17),hovertemplate="%{label}: %{value} wins<extra></extra>"))
    fig.add_annotation(x=.5,y=.5,text=f"<b>{count}</b><br>matches",showarrow=False,font=dict(size=18,color=TEXT))
    chart(fig,285,True)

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
    st.markdown(f'<div class="forecast-head"><span>PRE-MATCH FORECAST</span><strong>Winner pick: {escape(pick)}</strong></div>',unsafe_allow_html=True)
    st.markdown(f'<div class="score-grid"><div class="score-team a"><div class="team">{escape(a)}</div><div class="p">{p:.2%}</div><div class="sub">Chance of winning</div></div><div class="score-team b"><div class="team">{escape(b)}</div><div class="p">{q:.2%}</div><div class="sub">Chance of winning</div></div></div><div class="probbar"><div class="first" style="width:{p*100}%"></div><div class="second" style="width:{q*100}%"></div></div>',unsafe_allow_html=True)
    st.caption("Pre-match estimate assuming a decisive result, not a guarantee.")
    st.markdown("### Match-up at a glance")
    metrics=st.columns(3)
    metrics[0].metric("Recent form · wins",f"{wins(recent[a],a)} – {wins(recent[b],b)}",help=f"{a}: {len(recent[a])} matches; {b}: {len(recent[b])} matches.")
    metrics[1].metric("Last 10 meetings · wins",f"{wins(h2h,a)} – {wins(h2h,b)}",help=f"{len(h2h)} recorded meetings.")
    metrics[2].metric(f"{ground} · matches played",f"{len(venue[a])} – {len(venue[b])}",help="Recorded matches at this venue, not a win prediction.")
    st.caption(f"All comparisons show {a} first, {b} second.")
    left,right=st.columns([1.22,1])
    with left:
        with st.container(border=True):
            st.markdown("**Team win-rate comparison**")
            grouped_form()
            st.caption("Win percentages across three time windows.")
    with right:
        with st.container(border=True):
            st.markdown("**Head-to-head · last 10 meetings**")
            donut(h2h)
            st.caption("Actual wins in their most recent recorded meetings.")
    with st.container(border=True):
        st.markdown("**Recent match results**")
        result_heatmap()
        st.caption("Each square is a match. W = win, L = loss. Hover to see opponent, date and venue.")
    with st.container(border=True):
        st.markdown("**Latest head-to-head meetings · up to 12**")
        last_meetings()
        st.markdown(f'<span style="color:{BLUE}">● {escape(a)}</span> &nbsp;&nbsp; <span style="color:{GOLD}">● {escape(b)}</span>',unsafe_allow_html=True)
        st.caption("Each dot represents the actual winner of one meeting, oldest to newest.")
    st.caption(f"Venue data is limited to recorded results at {ground}; it does not measure pitch conditions.")
    with st.expander("What the predictor considered"):
        st.markdown("The model uses past match results, recent form, head-to-head history, strength ratings, venue experience and rest.")
        st.markdown("**Team strength rating**")
        ca,cb=st.columns(2)
        ca.metric(a,f"{result['team_a_elo']:.0f}")
        cb.metric(b,f"{result['team_b_elo']:.0f}")
        st.caption("A higher rating indicates stronger historical performance after accounting for opponents. This is a model rating, not an official ICC ranking.")
        st.markdown("**Recorded venue wins**")
        c1,c2=st.columns(2)
        c1.metric(a,f"{wins(venue[a],a)} / {len(venue[a])}")
        c2.metric(b,f"{wins(venue[b],b)} / {len(venue[b])}")
        st.caption("Small venue samples should be treated cautiously.")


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
    with st.container(border=True):
        st.markdown("**Performance against common opponents**")
        opponents_chart()
        st.caption("Win rate against the same opponents since 2022. Opponents must have at least three matches against each team; up to eight busiest match-ups are shown.")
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
