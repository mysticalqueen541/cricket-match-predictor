"""Merge source-checked match and phase summaries into the pre-match dataset.

Scorecards are aggregates, not a delivery archive. No synthetic deliveries are
created. Data is dated strictly before TARGET. Run after the career archive
builder and before training: python merge_scorecard_supplement.py.
"""
import json
from pathlib import Path
import pandas as pd
from config import RAW, PROCESSED, TARGET

MATCH_FILE = RAW / "afghanistan_scorecard_context.csv"
PHASE_FILE = RAW / "verified_scorecard_phases.csv"
RESULT_COLUMNS = ["date","team_a","team_b","winner","venue","source","match_id"]
CONTEXT_COLUMNS = ["match_id","date","venue","batting_first","chasing","target","winner"]
PHASE_COLUMNS = ["match_id","date","batting","bowling","venue","powerplay_runs","powerplay_wickets","innings_sixes"]

def match_key(day, a, b):
    return (str(day), *sorted((a,b)))

def merge_frames(results, contexts, phases, matches, summaries, cutoff):
    results, contexts, phases = [f.copy() for f in (results, contexts, phases)]
    lookup = {}
    ambiguous=set()
    for row in results.itertuples(index=False):
        key = match_key(row.date,row.team_a,row.team_b)
        if key in lookup:
            ambiguous.add(key)
            continue
        lookup[key] = row._asdict()
    context_lookup = {str(r.match_id): r._asdict() for r in contexts.itertuples(index=False)}
    phase_lookup = {str(r.match_id): r._asdict() for r in phases.itertuples(index=False)}
    new_r, new_c, new_p = [], [], []
    seen = set()
    for row in matches.itertuples(index=False):
        if row.date >= str(cutoff):
            raise ValueError(f"Post-cutoff supplement: {row.date}")
        key = match_key(row.date,row.first,row.second)
        if key in ambiguous or key in seen or row.first == row.second or row.winner not in (row.first,row.second):
            raise ValueError(f"Invalid/duplicate supplementary fixture: {key}")
        seen.add(key)
        if not row.source_url.startswith("https://") or not row.crosscheck_url.startswith("https://") or row.source_url == row.crosscheck_url:
            raise ValueError(f"Missing independent page reference: {key}")
        if key not in lookup:
            if not row.venue or not isinstance(row.venue,str):
                raise ValueError(f"Missing verified venue: {key}")
            mid = f"Scorecard-AFG-{row.date}-{row.second if row.first=='Afghanistan' else row.first}".replace(" ","-")
            y = dict(date=row.date,team_a="Afghanistan",team_b=row.second if row.first=="Afghanistan" else row.first,
                     winner=row.winner,venue=row.venue,source=row.crosscheck_url,match_id=mid)
            new_r.append(y)
            lookup[key]=y
        y=lookup[key]
        if y["winner"] != row.winner:
            raise ValueError(f"Result conflicts with archive: {key}")
        if row.venue and row.venue != y["venue"]:
            raise ValueError(f"Venue conflicts with archive: {key}")
        if row.context_eligible != 1:
            continue
        if row.target != row.first_runs+1 or row.first_runs==row.second_runs or min(row.first_runs,row.second_runs)<0:
            raise ValueError(f"Invalid regulation scores: {key}")
        if (row.first if row.first_runs>row.second_runs else row.second)!=row.winner:
            raise ValueError(f"Score/result mismatch: {key}")
        c=dict(match_id=y["match_id"],date=row.date,venue=y["venue"], batting_first=row.first,
               chasing=row.second,target=int(row.target),winner=row.winner)
        if y["match_id"] in context_lookup:
            if any(context_lookup[y["match_id"]][k]!=c[k] for k in CONTEXT_COLUMNS):
                raise ValueError(f"Context conflicts with archive: {key}")
        else:
            new_c.append(c)
            context_lookup[y["match_id"]]=c
    seen=set()
    for row in summaries.itertuples(index=False):
        key=match_key(row.date,row.first,row.second)
        if row.date>=str(cutoff) or key in ambiguous or key in seen or key not in lookup or not row.source_url.startswith("https://"):
            raise ValueError(f"Invalid/duplicate phase fixture: {key}")
        seen.add(key)
        y=lookup[key]; mid=y["match_id"]
        c=context_lookup.get(mid)
        if c is None or (c["batting_first"],c["chasing"],c["target"]-1)!=(row.first,row.second,row.first_innings_runs):
            raise ValueError(f"Phase totals/order mismatch: {key}")
        if not (0<=row.powerplay_runs<=row.first_innings_runs and 0<=row.powerplay_wickets<=10 and 0<=6*row.innings_sixes<=row.first_innings_runs):
            raise ValueError(f"Impossible phase metrics: {key}")
        p=dict(match_id=mid,date=row.date,batting=row.first,bowling=row.second,venue=y["venue"],
               powerplay_runs=int(row.powerplay_runs),powerplay_wickets=int(row.powerplay_wickets),innings_sixes=int(row.innings_sixes))
        if mid in phase_lookup:
            if any(phase_lookup[mid][k]!=p[k] for k in PHASE_COLUMNS):
                raise ValueError(f"Phase conflict: {key}")
        else:
            new_p.append(p); phase_lookup[mid]=p
    def join(f,rows,cols):
        if rows:
            f=pd.concat([f,pd.DataFrame(rows,columns=cols)],ignore_index=True)
        return f[cols].sort_values(["date","match_id"]).reset_index(drop=True)
    return (join(results,new_r,RESULT_COLUMNS),join(contexts,new_c,CONTEXT_COLUMNS),
            join(phases,new_p,PHASE_COLUMNS),{"new_results":len(new_r),"new_contexts":len(new_c),"new_phases":len(new_p)})

def apply():
    paths=[PROCESSED/f for f in ("career_results.csv.gz","career_context.csv.gz","phase_history.csv.gz")]
    frames=[pd.read_csv(f,dtype={"match_id":str}) for f in paths]
    raw=pd.read_csv(MATCH_FILE,keep_default_na=False)
    phase=pd.read_csv(PHASE_FILE,keep_default_na=False)
    r,c,p,added=merge_frames(*frames,raw,phase,TARGET)
    for f,frame in zip(paths,(r,c,p)):
        frame.to_csv(f,index=False,compression={"method":"gzip","mtime":0})
    evidence_path=PROCESSED/"career_evidence.json"
    e=json.loads(evidence_path.read_text())
    e.update(decisive_results_including_supplements=len(r),scorecard_only_results=int((~r.source.isin(["Cricsheet","Cricbuzz licensed export"])).sum()),
             full_innings_context_matches=len(c),phase_matches=len(p),
             multi_source_scorecards={"afghanistan_decisive_results_including_super_over":len(raw),
                 "afghanistan_regulation_contexts":int(raw.context_eligible.sum()),
                 "phase_scorecard_summaries":len(phase),
                 "sources":sorted(set(raw.crosscheck_source.unique().tolist()+["SportsDB","Cricbuzz"])),
                 "not_delivery_data":True,"cutoff_exclusive":str(TARGET)})
    evidence_path.write_text(json.dumps(e,indent=2)+"\n")
    print(added)
    return added

if __name__=="__main__":
    apply()
