"""Verified scorecard supplement: descriptive statistics only, never model inputs."""
import json
import pandas as pd
from config import RAW, TARGET

def load_series():
    return json.loads((RAW/"december_series_scorecards.json").read_text())

def merge_series(matches,players,venues,styles,context):
    data=load_series()
    players,venues,styles,context=[x.copy() for x in (players,venues,styles,context)]
    aliases=data["squads"]
    by_id=matches.set_index("match_id")
    for m in data["matches"]:
        mid=m["match_id"]
        rec=by_id.loc[mid]
        first,chase=m["innings"]; a,b=first["team"],chase["team"]
        assert str(rec.date)==m["date"] and m["date"]<str(TARGET)
        assert {rec.team_a,rec.team_b}=={a,b} and rec.winner==m["winner"] and rec.venue==m["venue"]
        assert mid not in set(context.match_id.astype(str))
        assert (a if first["total"]>chase["total"] else b)==m["winner"]
        for inn,other in ((first,b),(chase,a)):
            t=inn["team"]
            assert sum(x[1] for x in inn["bat"])+inn["extras"]==inn["total"]
            assert sum(x[2] for x in inn["bat"])==inn["balls"]==sum(x[1] for x in inn["bowl"])
            assert sum(x[2] for x in inn["bowl"])+inn["uncredited_extras"]==inn["total"]
            assert sum(x[3] for x in inn["bowl"])+inn["runouts"]==inn["wickets"]
            def add(team,name,cols,vals):
                alias=aliases[team][name]
                mask=(players.team==team)&(players.player==alias)
                if mask.sum()!=1:
                    raise ValueError(f"Unverified archive player mapping: {name}")
                players.loc[mask,cols]=players.loc[mask,cols].to_numpy()+vals
            for name,runs,balls in inn["bat"]:
                add(t,name,["runs","balls_faced","innings"],[runs,balls,1])
            for name,balls,runs,wickets in inn["bowl"]:
                add(other,name,["legal_balls","runs_conceded","wickets"],[balls,runs,wickets])
        win_first=int(m["winner"]==a)
        vm=venues.venue==m["venue"]
        assert vm.sum()==1
        vcols=["matches","first_innings_runs","bat_first_wins","chase_wins"]
        venues.loc[vm,vcols]=venues.loc[vm,vcols].to_numpy()+[1,first["total"],win_first,1-win_first]
        styles.loc[styles.team==a,["bat_first_matches","bat_first_wins"]]+= [1,win_first]
        styles.loc[styles.team==b,["chase_matches","chase_wins"]]+= [1,1-win_first]
        context=pd.concat([context,pd.DataFrame([{"match_id":mid,"date":m["date"],"venue":m["venue"],"batting_first":a,"chasing":b,"target":first["total"]+1,"winner":m["winner"],"toss_winner":m["toss_winner"],"toss_decision":m["toss_decision"]}])],ignore_index=True)
    return players,venues,styles,context
