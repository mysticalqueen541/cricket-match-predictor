"""Public Cricbuzz scorecard reader for the verified Pune fixture.

Does not log in, call private endpoints, or bypass access restrictions. The
public page may be delayed or change format; callers must provide manual fallback.
"""
from __future__ import annotations
from datetime import datetime,timezone
import json,re
from urllib.request import Request,urlopen

MATCH_ID=151668
SCORECARD_URL="https://www.cricbuzz.com/live-cricket-scorecard/151668/sri-lanka-tour-of-india-2026-3rd-t20i"
EXPECTED_TEAMS={"India","Sri Lanka"}

def overs_to_balls(value):
    string=str(value)
    m=re.fullmatch(r"(\d{1,2})(?:\.([0-5]))?",string)
    if not m: raise ValueError("Unexpected overs format from scorecard.")
    balls=int(m[1])*6+int(m[2] or "0")
    if not 0<=balls<=120: raise ValueError("Non-standard innings length.")
    return balls

def _parse_payload(html):
    # Next.js renders the published scorecard data into the page's script
    # chunks. Decode JSON rather than evaluating any code.
    chunks=[]
    for m in re.finditer(re.escape("self.__next_f.push("),html):
        try: item,_=json.JSONDecoder().raw_decode(html[m.end():])
        except (ValueError,IndexError): continue
        if isinstance(item,list) and len(item)>1 and isinstance(item[1],str):
            chunks.append(item[1])
    content="".join(chunks)
    marker='"scorecardApiData":'
    for m in re.finditer(re.escape(marker),content):
        try:
            obj,_=json.JSONDecoder().raw_decode(content[m.end():].lstrip())
            if isinstance(obj,dict) and isinstance(obj.get("matchHeader"),dict):
                return obj
        except ValueError: continue
    raise ValueError("The scorecard source is not returning structured scores.")

def parse_scorecard(html,match_id=MATCH_ID,expected_teams=EXPECTED_TEAMS):
    d=_parse_payload(html); h=d["matchHeader"]
    if int(h.get("matchId",-1))!=match_id or h.get("matchFormat")!="T20":
        raise ValueError("Wrong fixture or format returned.")
    team_names={h.get("team1",{}).get("name"),h.get("team2",{}).get("name")}
    if team_names!=expected_teams: raise ValueError("Scorecard team mismatch.")
    state=str(h.get("state","")); complete=bool(h.get("complete") or d.get("isMatchComplete"))
    status=str(h.get("status") or d.get("status") or state)
    cards=sorted(d.get("scoreCard") or [],key=lambda c:int(c["inningsId"]))
    if len(cards)>2 or h.get("revisedTarget"):
        return {"status":status,"state":state,"complete":complete,"unsupported":True,"innings":[],"winner":h.get("result",{}).get("winningTeam")}
    out=[]
    for card in cards:
        sc=card["scoreDetails"]; bt=card["batTeamDetails"]
        if int(card.get("matchId",-1))!=match_id or bt.get("batTeamName") not in expected_teams:
            raise ValueError("Scorecard innings mismatch.")
        if sc.get("revisedOvers") not in (None,0,20):
            return {"status":status,"state":state,"complete":complete,"unsupported":True,"innings":[],"winner":h.get("result",{}).get("winningTeam")}
        balls=overs_to_balls(sc["overs"])
        # The published overs notation is the legal-ball count.
        r=int(sc["runs"]); w=int(sc["wickets"])
        if not (0<=r<=500 and 0<=w<=10): raise ValueError("Invalid scorecard total.")
        bats=bt.get("batsmenData") or {}
        sixes=sum(int(v.get("sixes",0)) for v in bats.values()) if bats else None
        out.append({"innings":int(card["inningsId"]),"batting":bt["batTeamName"],"runs":r,"wickets":w,"balls":balls,"sixes":sixes,"source_timestamp":card.get("timeScore")})
    if [a["innings"] for a in out]!=list(range(1,len(out)+1)) or len({a["batting"] for a in out})!=len(out):
        raise ValueError("Incomplete or duplicate innings.")
    winner=h.get("result",{}).get("winningTeam")
    if winner not in expected_teams: winner=None
    if len(out)==2 and out[0]["balls"]<120 and out[0]["wickets"]<10:
        return {"status":status,"state":state,"complete":complete,"unsupported":True,"innings":[],"winner":winner}
    return {"status":status,"state":state,"complete":complete,"unsupported":False,"innings":out,"winner":winner}

def fetch_scorecard():
    # One public page request per refresh, cache handled by the app.
    req=Request(SCORECARD_URL,headers={"User-Agent":"The-Cricket-Decoded/1.0 (public scorecard reader)","Accept":"text/html"})
    with urlopen(req,timeout=10) as response:
        html=response.read(8_000_001)
        if len(html)>8_000_000: raise ValueError("Unexpected scorecard response size.")
        if response.status!=200: raise ValueError("Scorecard unavailable.")
    result=parse_scorecard(html.decode("utf-8",errors="replace"))
    result["checked_at"]=datetime.now(timezone.utc).isoformat()
    return result
