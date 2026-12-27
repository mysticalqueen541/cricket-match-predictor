"""Companion UI for the existing Streamlit pre-match page."""
from datetime import datetime,timedelta,timezone
from html import escape
import streamlit as st
from live_forecasts import load_live,live_forecast
from live_score import SCORECARD_URL,fetch_scorecard
from config import TEAM_A,TEAM_B,VENUE

IST=timezone(timedelta(hours=5,minutes=30))

@st.cache_data(ttl=30,show_spinner=False)
def cached_scorecard():
    return fetch_scorecard()

def clock(value):
    try:
        dt=datetime.fromtimestamp(float(value)/1000,timezone.utc).astimezone(IST)
        return dt.strftime("%H:%M:%S IST")
    except (ValueError,TypeError,OverflowError): return "Not supplied"

def current_score(state):
    return f"{state['runs']}/{state['wickets']} ({state['balls']//6}.{state['balls']%6} ov)"

def render_prediction(model,state,a,b,ground,inn,card,winner_panel):
    batting=inn["batting"]; bowling=b if batting==a else a
    runs,wickets,balls=[int(inn[k]) for k in ("runs","wickets","balls")]
    target=inn.get("target")
    res=live_forecast(model,state,batting,bowling,ground,int(inn["innings"]),runs,wickets,balls,target)
    st.markdown(f"### {escape(batting)} · {current_score(inn)}")
    cols=st.columns(3)
    if inn["innings"]==1:
        with cols[0]: card("Projected first-innings total",f"<div class='projected'>{res['projected']}<small> runs</small></div>",side="a")
        with cols[1]: card("Current run rate",f"<div class='projected'>{runs*6/balls:.2f}</div>" if balls else "<h3>—</h3>")
        with cols[2]: card("Legal balls remaining",f"<div class='projected'>{0 if wickets==10 else 120-balls}</div>",side="b")
    else:
        need=max(0,target-runs); left=0 if wickets==10 else 120-balls
        with cols[0]: card("Runs needed",f"<div class='projected'>{need}</div>",side="a")
        with cols[1]: card("Balls remaining",f"<div class='projected'>{left}</div>")
        with cols[2]: card("Required run rate",f"<div class='projected'>{need*6/left:.2f}</div>" if left else "<h3>—</h3>",side="b")
    p=res["probability_batting"]
    if p is None: st.info("Scores tied after the regulation chase. Super over result not modelled.")
    else:
        label="REGULATION CHASE RESULT" if res["state"]=="chase_complete" else "LIVE MATCH WIN PROBABILITY"
        winner_panel(a,b,p if batting==a else 1-p,label)
    if res["state"]=="innings_break": st.caption("First innings finished. The chase model will activate at the second innings.")

def track_cards(data,a,b):
    """Compare today's three immutable pre-match Instagram predictions."""
    if {a,b}!={TEAM_A,TEAM_B}:return
    first=data["innings"][0] if data["innings"] else None
    if not first:return
    complete_first=len(data["innings"])==2 or first["balls"]==120 or first["wickets"]==10 or data["complete"] or data.get("state") in ("Innings Break","InningsBreak")
    def mark(hit,done): return "Correct" if hit else "Missed" if done else "Pending"
    st.markdown("### Pre-match prediction tracker")
    for col,label,status in zip(st.columns(3),["India to win","First innings 160+ runs","First innings 5+ sixes"],
        [mark(data["winner"]==TEAM_A,data["complete"]) if not data["complete"] or data["winner"] else "No result",
         mark(first["runs"]>=160,complete_first),
         mark(first["sixes"]>=5,complete_first) if first["sixes"] is not None else "Data unavailable"]):
        with col:
            st.metric(label,status)

def render_live(a,b,ground,career_model,forecast,card,winner_panel):
    if a==b:
        st.warning("Select two different teams.");return
    try:
        model=load_live()
        pre,state=career_model()
    except Exception as exc:
        st.error(f"Live forecast is unavailable: {exc}");return
    exact={a,b}=={TEAM_A,TEAM_B} and ground==VENUE
    opts=["Automatic scorecard","Manual score"] if exact else ["Manual score"]
    mode=st.radio("Live score source",opts,horizontal=True,key="live_source")
    if mode=="Automatic scorecard":
        st.caption("Auto-refresh every 30 seconds while this page is open. Cricbuzz may publish scores with a delay.")
        st.link_button("Open Cricbuzz scorecard",SCORECARD_URL)
        @st.fragment(run_every="30s")
        def auto():
            try:
                data=cached_scorecard()
            except Exception:
                st.warning("Cricbuzz scorecard unavailable. Switch to Manual score to continue tracking the match.")
                return
            checked=datetime.fromisoformat(data["checked_at"]).astimezone(IST).strftime("%H:%M:%S IST")
            st.caption(f"Scorecard checked {checked} · {data['status']}")
            if data["unsupported"]:
                st.warning("Reduced-over, revised-target or super-over match. The standard 20-over model is not valid.")
                return
            if data["complete"]:
                if data["winner"]: winner_panel(a,b,1.0 if data["winner"]==a else 0.0,"OFFICIAL MATCH RESULT")
                else: st.info("Match completed without a confirmed winner.")
                track_cards(data,a,b);return
            if not data["innings"]:
                res=forecast(pre,state,a,b,ground)
                if res["probability_a"] is not None:
                    winner_panel(a,b,res["probability_a"],"PRE-MATCH WIN PROBABILITY")
                st.info("Waiting for the first delivery. Live predictions will activate when the scorecard begins updating.")
                return
            inn=dict(data["innings"][-1])
            if inn["innings"]==2:inn["target"]=data["innings"][0]["runs"]+1
            st.caption(f"Source score timestamp: {clock(inn.get('source_timestamp'))}")
            try: render_prediction(model,state,a,b,ground,inn,card,winner_panel)
            except ValueError as exc: st.warning(str(exc))
            track_cards(data,a,b)
        auto()
    else:
        st.caption("Manual score · enter the latest score after each delivery. Only standard 20-over matches are supported.")
        key=f"manual_{a}_{b}_{ground}_"
        inn=st.radio("Innings",[1,2],format_func=lambda x:"First innings" if x==1 else "Second innings (chase)",horizontal=True,key=key+"inn")
        batting=st.radio("Batting team",[a,b],horizontal=True,key=key+"bat")
        col1,col2,col3,col4=st.columns(4)
        with col1: runs=st.number_input("Runs",0,500,0,1,key=key+str(inn)+"runs")
        with col2: wickets=st.number_input("Wickets",0,10,0,1,key=key+str(inn)+"wk")
        with col3: overs=st.number_input("Completed overs",0,20,0,1,key=key+str(inn)+"overs")
        with col4: balls=st.number_input("Balls in over",0,5 if overs<20 else 0,0,1,key=key+str(inn)+"balls")
        target=st.number_input("Target (first innings + 1)",min_value=1,max_value=501,value=180,key=key+"target") if inn==2 else None
        score={"innings":inn,"batting":batting,"runs":int(runs),"wickets":int(wickets),"balls":int(overs)*6+int(balls),"target":target}
        try:
            render_prediction(model,state,a,b,ground,score,card,winner_panel)
        except ValueError as exc:st.warning(str(exc))
    st.caption("In-play model · trained on historical T20I delivery states; 2026 held out for testing. Forecasts are estimates.")
