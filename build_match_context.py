"""Aggregate pre-cutoff scorecard scenarios and direct player battles from Cricsheet."""
import argparse, collections, hashlib, json, zipfile
from pathlib import Path
import pandas as pd
from config import MATCHES, PROCESSED, TARGET
from collect_data import team

def build(archive):
    matches=pd.read_csv(MATCHES,dtype=str,keep_default_na=False)
    matches=matches[matches.source.eq("Cricsheet")]
    leaders=pd.read_csv(PROCESSED/"player_leaders_2026.csv")
    ids={(r.team,str(r.player_id)):r.player for r in leaders.itertuples()}
    # Only players with recorded 2026 activity; historical head-to-head since 2022.
    pair=collections.defaultdict(lambda:[0,0,0])
    context=[]
    credited={"bowled","caught","caught and bowled","lbw","stumped","hit wicket"}
    with zipfile.ZipFile(archive) as z:
        for r in matches.itertuples(index=False):
            data=json.loads(z.read(r.match_id+".json")); info=data["info"]
            if str(max(info["dates"]))!=r.date or {team(t) for t in info["teams"]}!={r.team_a,r.team_b} or team(info["outcome"].get("winner",info["outcome"].get("eliminator","")))!=r.winner or r.date>=str(TARGET):
                raise ValueError(f"Source mismatch: {r.match_id}")
            innings=[i for i in data["innings"] if not i.get("super_over")]
            registry=info.get("registry",{}).get("people",{})
            for inn in innings:
                bt=team(inn["team"]); bw=r.team_b if bt==r.team_a else r.team_a
                for ov in inn.get("overs",[]):
                    for d in ov.get("deliveries",[]):
                        batter,bowler=d["batter"],d["bowler"]
                        bid=registry.get(batter,batter); wid=registry.get(bowler,bowler)
                        if (bt,bid) not in ids or (bw,wid) not in ids: continue
                        k=(bt,bw,bid,wid); x=pair[k]; extra=d.get("extras",{})
                        x[0]+=d["runs"]["batter"]
                        x[1]+=int("wides" not in extra and ("noballs" not in extra or d["runs"]["batter"]>0))
                        x[2]+=sum(w["kind"] in credited and w["player_out"]==batter for w in d.get("wickets",[]))
            outcome=info["outcome"]
            if len(innings)!=2 or info.get("overs")!=20 or outcome.get("method") or outcome.get("eliminator") or outcome.get("result")=="tie": continue
            target=innings[1].get("target",{})
            if target.get("overs",20)!=20: continue
            total=sum(d["runs"]["total"] for ov in innings[0]["overs"] for d in ov["deliveries"])+sum(innings[0].get("penalty_runs",{}).values())
            if target.get("runs",total+1)!=total+1: continue
            toss=info.get("toss",{})
            context.append([r.match_id,r.date,r.venue,team(innings[0]["team"]),team(innings[1]["team"]),total+1,r.winner,team(toss["winner"]) if toss.get("winner") else "",toss.get("decision","")])
    # Retain meaningful encounters, with the threshold explicit in the UI.
    out=[[a,b,ids[(a,bi)],ids[(b,wi)],*v] for (a,b,bi,wi),v in pair.items() if v[1]>=12]
    pd.DataFrame(out,columns=["batting_team","bowling_team","batter","bowler","runs","balls","dismissals"]).sort_values(["batting_team","bowling_team","batter","bowler"]).to_csv(PROCESSED/"player_battles.csv.gz",index=False)
    pd.DataFrame(context,columns=["match_id","date","venue","batting_first","chasing","target","winner","toss_winner","toss_decision"]).to_csv(PROCESSED/"match_context.csv.gz",index=False)
    meta={"source":"https://cricsheet.org/downloads/t20s_male_json.zip","match_data_sha256":hashlib.sha256(MATCHES.read_bytes()).hexdigest(),"cutoff":str(TARGET),"matches_checked":len(matches),"scenario_matches":len(context),"battle_rows":len(out),"minimum_balls":12}
    (PROCESSED/"match_context.json").write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);build(p.parse_args().archive)
