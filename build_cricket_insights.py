"""Build descriptive cricket statistics from the official Cricsheet men's T20I JSON ZIP.
Only verified Cricsheet match IDs already in matches.csv are eligible. No training.
Run: python build_cricket_insights.py /path/to/t20s_male_json.zip
"""
import argparse,collections,hashlib,json,zipfile
from pathlib import Path
import pandas as pd
from config import MATCHES,PROCESSED,TARGET
from collect_data import team

def build(archive):
    matches=pd.read_csv(MATCHES,dtype=str,keep_default_na=False)
    matches=matches[matches.source.eq("Cricsheet")]
    stats=collections.defaultdict(lambda:[0,0,0,0,0,0])
    venue=collections.defaultdict(lambda:[0,0,0,0])
    team_style=collections.defaultdict(lambda:[0,0,0,0])
    coverage=collections.Counter()
    credited={"bowled","caught","caught and bowled","lbw","stumped","hit wicket"}
    with zipfile.ZipFile(archive) as z:
        for r in matches.itertuples(index=False):
            data=json.loads(z.read(r.match_id+".json")); info=data["info"]
            if (str(max(info["dates"]))!=r.date or team(info["outcome"].get("winner",info["outcome"].get("eliminator","")))!=r.winner
                or {team(t) for t in info["teams"]}!={r.team_a,r.team_b} or r.date>=str(TARGET)):
                raise ValueError(f"Source mismatch in {r.match_id}")
            innings=[i for i in data["innings"] if not i.get("super_over")]
            # Player totals from actual 2026 regulation deliveries, including rain-affected games.
            if r.date.startswith(str(TARGET.year)):
                coverage["player_matches"]+=1
                for t in (r.team_a,r.team_b): coverage[t]+=1
                ids=info.get("registry",{}).get("people",{})
                for inn in innings:
                    batting=team(inn["team"]);bowling=r.team_b if batting==r.team_a else r.team_a
                    bat_seen=set()
                    for over in inn.get("overs",[]):
                        for d in over.get("deliveries",[]):
                            batter=d["batter"];bowler=d["bowler"];extras=d.get("extras",{})
                            bat_key=(batting,ids.get(batter,batter),batter);bowl_key=(bowling,ids.get(bowler,bowler),bowler)
                            bat_seen.add(bat_key)
                            if d.get("non_striker"):
                                ns=d["non_striker"];bat_seen.add((batting,ids.get(ns,ns),ns))
                            stats[bat_key][0]+=d["runs"]["batter"]
                            # Scorecard convention used here: exclude wides and unscored no-balls.
                            stats[bat_key][1]+=int("wides" not in extras and ("noballs" not in extras or d["runs"]["batter"]>0))
                            stats[bowl_key][3]+=sum(w["kind"] in credited for w in d.get("wickets",[]))
                            stats[bowl_key][4]+=int("wides" not in extras and "noballs" not in extras)
                            stats[bowl_key][5]+=d["runs"]["total"]-sum(extras.get(k,0) for k in ("byes","legbyes","penalty"))
                    for key in bat_seen: stats[key][2]+=1
            # Standard 20-over matches: omit DLS/revised-target games and eliminators.
            outcome=info["outcome"]
            if len(innings)!=2 or info.get("overs")!=20 or outcome.get("method") or outcome.get("eliminator") or outcome.get("result")=="tie":
                continue
            bat_first=team(innings[0]["team"]);chase=team(innings[1]["team"])
            if {bat_first,chase}!={r.team_a,r.team_b}: continue
            # Exclude explicit reduced-over/revised targets.
            target=innings[1].get("target",{})
            if target.get("overs",20)!=20: continue
            runs=sum(d["runs"]["total"] for ov in innings[0].get("overs",[]) for d in ov.get("deliveries",[]))
            runs+=sum(innings[0].get("penalty_runs",{}).values())
            first=int(r.winner==bat_first)
            v=venue[r.venue];v[0]+=1;v[1]+=runs;v[2]+=first;v[3]+=1-first
            s=team_style[bat_first];s[0]+=1;s[1]+=first
            s=team_style[chase];s[2]+=1;s[3]+=1-first
    # Combine alternate display names sharing a registry ID.
    merged={}
    for (t,uid,name),values in stats.items():
        key=(t,uid)
        if key not in merged: merged[key]=[name,*values]
        else:
            for i,x in enumerate(values,1): merged[key][i]+=x
    players=pd.DataFrame([(t,uid,*v) for (t,uid),v in merged.items()],columns=["team","player_id","player","runs","balls_faced","innings","wickets","legal_balls","runs_conceded"])
    grounds=pd.DataFrame([(v,*n) for v,n in venue.items()],columns=["venue","matches","first_innings_runs","bat_first_wins","chase_wins"])
    styles=pd.DataFrame([(t,*n) for t,n in team_style.items()],columns=["team","bat_first_matches","bat_first_wins","chase_matches","chase_wins"])
    for filename,frame,sort in [("player_leaders_2026.csv",players,["team","player"]),("venue_context.csv",grounds,["venue"]),("team_innings_record.csv",styles,["team"])]:
        frame.sort_values(sort).to_csv(PROCESSED/filename,index=False)
    meta={"source":"https://cricsheet.org/downloads/t20s_male_json.zip","archive_sha256":hashlib.sha256(Path(archive).read_bytes()).hexdigest(),"match_data_sha256":hashlib.sha256(MATCHES.read_bytes()).hexdigest(),"cricsheet_matches_checked":len(matches),"player_year":TARGET.year,"player_matches":coverage.pop("player_matches",0),"player_matches_by_team":dict(sorted(coverage.items())),"standard_venue_matches":int(grounds.matches.sum()),"cutoff":str(TARGET),"notes":"Afghanistan and manually supplemented BCCI results are missing from ball-by-ball insights. Player leaders describe recorded 2026 performances, not a selected XI. No model retraining."}
    (PROCESSED/"cricket_insights.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps({**meta,"player_matches_by_team":{t:meta["player_matches_by_team"].get(t,0) for t in ["India","Sri Lanka","Afghanistan"]}},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);build(p.parse_args().archive)
