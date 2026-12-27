"""Validate a user-authorized, normalized delivery export. No web scraping.

The export is mapped to verified match-level ledger IDs, not guessed from
commentary or the final score. See README for the input contract.
"""
import json
from pathlib import Path
from urllib.parse import urlparse
import zipfile
import pandas as pd
from config import MATCHES,TARGET
from collect_data import team,venue
from series_supplement import load_series

NOT_OUT={"retired hurt","retired not out"}
EXTRAS={"wides","noballs","byes","legbyes","penalty"}
WICKET_KINDS={"bowled","caught","caught and bowled","lbw","stumped","hit wicket","run out","retired out","retired hurt","retired not out","obstructing the field","timed out","hit the ball twice","handled the ball"}

def integer(x):
    return type(x) is int and x>=0

def validate_innings(inn,scorecard,reg):
    if inn["team"]!=scorecard["team"]:
        raise ValueError("Innings scorecard team mismatch")
    total=legal=wickets=0
    penalty=inn.get("penalty_runs",{})
    if not all(integer(v) for v in penalty.values()):
        raise ValueError("Invalid innings penalty")
    total+=sum(penalty.values())
    overs=inn.get("overs",[])
    if not overs:
        raise ValueError("Missing delivery records")
    seen_out=set()
    for index,over in enumerate(overs):
        if over["over"]!=index or not over["deliveries"]:
            raise ValueError("Missing/duplicated over")
        over_legal=0
        for d in over["deliveries"]:
            if any(not reg.get(d[k]) for k in ("batter","bowler","non_striker")) or d["batter"]==d["non_striker"]:
                raise ValueError("Missing or invalid stable player identity")
            runs=d["runs"]; extra=d.get("extras",{})
            if not all(integer(runs[k]) for k in ("batter","extras","total")) or set(extra)-EXTRAS or not all(integer(v) for v in extra.values()):
                raise ValueError("Invalid runs/extras")
            if runs["extras"]!=sum(extra.values()) or runs["total"]!=runs["batter"]+runs["extras"] or ("wides" in extra and ("noballs" in extra or runs["batter"])):
                raise ValueError("Delivery totals do not reconcile")
            total+=runs["total"]
            over_legal+=int("wides" not in extra and "noballs" not in extra)
            for w in d.get("wickets",[]):
                if w["kind"] not in WICKET_KINDS or w["player_out"] not in reg:
                    raise ValueError("Invalid wicket record")
                if w["kind"] not in NOT_OUT:
                    if w["player_out"] in seen_out:
                        raise ValueError("Duplicate dismissal")
                    seen_out.add(w["player_out"]);wickets+=1
        if over_legal>6 or (index<len(overs)-1 and over_legal!=6):
            raise ValueError("Incomplete or oversized over")
        legal+=over_legal
    if not all(integer(scorecard[k]) for k in ("runs","legal_balls","wickets")):
        raise ValueError("Invalid scorecard totals")
    if (total,legal,wickets)!=(scorecard["runs"],scorecard["legal_balls"],scorecard["wickets"]):
        raise ValueError("Delivery/official scorecard totals do not reconcile")

def load_verified_export(path,archive):
    data=json.loads(Path(path).read_text())
    if data.get("format")!="cricbuzz-normalized-v1" or not isinstance(data.get("matches"),list):
        raise ValueError("Expected cricbuzz-normalized-v1 authorized export")
    ledger=pd.read_csv(MATCHES,dtype=str,keep_default_na=False).set_index("match_id")
    if not ledger.index.is_unique:
        raise ValueError("Duplicate match IDs in ledger")
    archived=set(); player_names={}
    with zipfile.ZipFile(archive) as z:
        for filename in z.namelist():
            if not filename.endswith(".json"): continue
            i=json.loads(z.read(filename))["info"]
            archived.add((max(i["dates"]),*sorted(team(t) for t in i["teams"])))
            reg=i.get("registry",{}).get("people",{})
            for t,players in i.get("players",{}).items():
                for name in players:
                    if name in reg:
                        player_names.setdefault((team(t),name.casefold()),set()).add(reg[name])
    scorecards={m["match_id"]:m for m in load_series()["matches"]}
    verified={}
    for m in data["matches"]:
        mid=str(m["ledger_match_id"]); u=urlparse(m["source_url"])
        if u.scheme!="https" or u.hostname not in {"cricbuzz.com","www.cricbuzz.com","m.cricbuzz.com"} or not u.path.startswith(("/live-cricket-scores/","/live-cricket-full-commentary/","/live-cricket-scorecard/")):
            raise ValueError("Expected a Cricbuzz match source URL")
        if mid in verified or mid not in ledger.index or ledger.loc[mid,"source"]=="Cricsheet":
            raise ValueError("Export must map to a unique missing scorecard-ledger match")
        row=ledger.loc[mid]; obj=m["match"]; i=obj["info"]
        if i.get("gender")!="male" or i.get("team_type")!="international" or i.get("match_type") not in {"T20","IT20"} or not i.get("match_type_number"):
            raise ValueError("Non-official men's T20I")
        date=max(i["dates"]); a,b=sorted(team(t) for t in i["teams"])
        winner=team(i["outcome"].get("winner") or i["outcome"].get("eliminator") or "")
        if (date,a,b) in archived or date>=str(TARGET) or (date,a,b,winner,venue(i.get("city") or i.get("venue","")))!=(row.date,row.team_a,row.team_b,row.winner,row.venue):
            raise ValueError("Export fixture overlaps archive or mismatches verified ledger")
        reg=i["registry"]["people"]; rosters=i["players"]
        if set(team(t) for t in rosters)!={a,b}:
            raise ValueError("Incomplete team rosters")
        allowed={}
        for t,players in rosters.items():
            allowed[team(t)]=set(players)
            ids=[]
            for name in players:
                uid=reg.get(name)
                if not isinstance(uid,str) or not uid:
                    raise ValueError("Missing player ID")
                known=player_names.get((team(t),name.casefold()))
                if known and uid not in known:
                    raise ValueError("Known player ID crosswalk mismatch")
                ids.append(uid)
            if len(ids)!=len(set(ids)): raise ValueError("Duplicate roster player IDs")
        innings=[v for v in obj["innings"] if not v.get("super_over")]
        cards=m["scorecards"]
        if len(innings)!=2 or len(cards)!=2 or {team(v["team"]) for v in innings}!={a,b}:
            raise ValueError("Expected both complete regulation innings")
        for inn,card in zip(innings,cards):
            t=team(inn["team"]); other=b if t==a else a
            validate_innings(inn,card,reg)
            for over in inn["overs"]:
                for d in over["deliveries"]:
                    if {d["batter"],d["non_striker"]}-allowed[t] or d["bowler"] not in allowed[other] or any(w["player_out"] not in allowed[t] for w in d.get("wickets",[])):
                        raise ValueError("Delivery player not in verified roster")
            if mid in scorecards:
                reference=next(x for x in scorecards[mid]["innings"] if team(x["team"])==t)
                if (card["runs"],card["wickets"],card["legal_balls"])!=(reference["total"],reference["wickets"],reference["balls"]):
                    raise ValueError("Export does not match previously verified scorecard")
        if not i["outcome"].get("method") and not i["outcome"].get("eliminator") and i["outcome"].get("result")!="tie":
            first,second=cards
            if first["runs"]==second["runs"] or team((first if first["runs"]>second["runs"] else second)["team"])!=winner:
                raise ValueError("Scorecard winner does not reconcile")
        verified[mid]=obj
    return verified
