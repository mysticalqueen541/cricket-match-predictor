"""Separate career evidence from the frozen pre-match model data.
Run: python build_career_evidence.py /path/to/t20s_male_json.zip
"""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import zipfile
import pandas as pd
from collect_data import team, venue
from config import MATCHES, PROCESSED, TARGET
from series_supplement import load_series

SOURCE = "https://cricsheet.org/downloads/t20s_male_json.zip"
CREDITED = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
PAIR_COLUMNS = ["batting_team", "bowling_team", "batter", "bowler", "runs", "balls", "dismissals", "matches", "first_date", "last_date"]
RESULT_COLUMNS = ["date", "team_a", "team_b", "winner", "venue", "source", "match_id"]
CONTEXT_COLUMNS = ["match_id", "date", "venue", "batting_first", "chasing", "target", "winner"]

def build(archive, cricbuzz_export=None):
    # Use stable registry IDs for the aggregation; names from observed 2026 activity
    # are preferred so the existing verified squad alias mapping remains usable.
    leaders = pd.read_csv(PROCESSED / "player_leaders_2026.csv", dtype={"player_id":str})
    names = {(r.team, r.player_id): r.player for r in leaders.itertuples()}
    active = set(names)
    pair = defaultdict(lambda: [0, 0, 0, 0, "9999-99-99", ""])
    results, contexts = [], []
    players = defaultdict(lambda: [0,0,0,0,0,0])
    recent = defaultdict(lambda: [0,0,0,0,0,0])
    years = Counter()
    team_coverage = Counter()
    flags = Counter()
    seen_ids = set()
    seen_dates = []
    raw_balls = raw_runs = raw_outs = 0
    imported={}
    if cricbuzz_export:
        from cricbuzz_import import load_verified_export
        imported=load_verified_export(cricbuzz_export,archive)
    def source_matches():
        with zipfile.ZipFile(archive) as z:
            for file in sorted(z.namelist()):
                if file.endswith(".json"):
                    yield Path(file).stem,json.loads(z.read(file)),"Cricsheet"
        for mid,obj in imported.items():
            yield mid,obj,"Cricbuzz licensed export"
    for mid,data,source in source_matches():
        info = data["info"]
        if info.get("gender") != "male" or not (info.get("match_type") == "IT20" or (info.get("match_type") == "T20" and info.get("team_type") == "international" and info.get("match_type_number") is not None)):
            flags["non_official_or_wrong_format"] += 1
            continue
        date = max(info["dates"])
        if date >= str(TARGET):
            flags["after_cutoff"] += 1
            continue
        assert mid not in seen_ids, f"Duplicate match {mid}"
        seen_ids.add(mid)
        seen_dates.append(date)
        years[date[:4]] += 1
        a, b = sorted(team(t) for t in info["teams"])
        team_coverage.update((a,b))
        ground = venue(info.get("city") or info.get("venue",""))
        outcome = info["outcome"]
        winner = team(outcome.get("winner") or outcome.get("eliminator") or "")
        decisive = winner in (a,b)
        if decisive:
            results.append([date,a,b,winner,ground,source,mid])
        else:
            flags["non_decisive"] += 1
        reg = info.get("registry",{}).get("people",{})
        innings = [i for i in data.get("innings",[]) if not i.get("super_over")]
        match_pairs = set()
        match_has_delivery = False
        for inn in innings:
            bt = team(inn["team"])
            assert bt in (a,b)
            bw = b if bt == a else a
            bat_seen = set()
            for over in inn.get("overs", []):
                for d in over.get("deliveries", []):
                    match_has_delivery = True
                    batter, bowler = d["batter"], d["bowler"]
                    # Missing registry IDs must never silently merge unrelated people.
                    bid = reg.get(batter)
                    wid = reg.get(bowler)
                    assert bid and wid, f"Missing registry ID: {mid}, {batter}, {bowler}"
                    bk, wk = (bt,bid),(bw,wid)
                    names.setdefault(bk,batter)
                    names.setdefault(wk,bowler)
                    if date.startswith(str(TARGET.year)):
                        active.update((bk,wk))
                    bat_seen.add(bk)
                    ns = d.get("non_striker")
                    if ns and reg.get(ns):
                        nk = (bt,reg[ns])
                        names.setdefault(nk,ns)
                        bat_seen.add(nk)
                        if date.startswith(str(TARGET.year)):
                            active.add(nk)
                    runs = d["runs"]["batter"]
                    ex = d.get("extras", {})
                    # Match existing scorecard convention: wides and unscored
                    # no-balls are excluded from balls faced.
                    balls = int("wides" not in ex and ("noballs" not in ex or runs > 0))
                    outs = sum(w["kind"] in CREDITED and w["player_out"] == batter for w in d.get("wickets",[]))
                    assert runs >= 0 and outs <= 1
                    raw_balls += balls; raw_runs += runs; raw_outs += outs
                    k = (bk,wk)
                    x = pair[k]
                    x[0] += runs; x[1] += balls; x[2] += outs
                    x[4] = min(x[4],date); x[5] = max(x[5],date)
                    match_pairs.add(k)
                    for accumulator in (players,recent) if date.startswith(str(TARGET.year)) else (players,):
                        accumulator[bk][0] += runs; accumulator[bk][1] += balls
                        accumulator[wk][3] += sum(w["kind"] in CREDITED for w in d.get("wickets",[]))
                        accumulator[wk][4] += int("wides" not in ex and "noballs" not in ex)
                        accumulator[wk][5] += d["runs"]["total"] - sum(ex.get(k,0) for k in ("byes","legbyes","penalty"))
            for k in bat_seen:
                players[k][2] += 1
                if date.startswith(str(TARGET.year)):
                    recent[k][2] += 1
        for k in match_pairs:
            pair[k][3] += 1
        flags["matches_with_deliveries"] += int(match_has_delivery)
        if not decisive or len(innings)!=2 or info.get("overs")!=20 or outcome.get("method") or outcome.get("eliminator") or outcome.get("result")=="tie":
            continue
        first, chase = innings
        target = chase.get("target",{})
        if target.get("overs",20) != 20:
            continue
        total = sum(d["runs"]["total"] for ov in first.get("overs",[]) for d in ov.get("deliveries",[])) + sum(first.get("penalty_runs",{}).values())
        if target.get("runs",total+1) != total+1:
            continue
        contexts.append([mid,date,ground,team(first["team"]),team(chase["team"]),total+1,winner])
    # Validate complete delivery aggregation before applying active-player display filter.
    assert sum(v[0] for v in pair.values()) == raw_runs == sum(v[0] for v in players.values())
    assert sum(v[1] for v in pair.values()) == raw_balls == sum(v[1] for v in players.values())
    assert sum(v[2] for v in pair.values()) == raw_outs == sum(v[3] for v in players.values())
    assert len(seen_ids) == sum(years.values())
    # Preserve verified recent scorecard-only results without inventing pair-level deliveries.
    existing = pd.read_csv(MATCHES,dtype=str,keep_default_na=False)
    for r in existing.itertuples(index=False):
        if r.source != "Cricsheet" and r.match_id not in seen_ids and r.date < str(TARGET):
            results.append([getattr(r,k) for k in RESULT_COLUMNS])
    for m in load_series()["matches"]:
        if m["match_id"] in seen_ids:
            continue
        first,chase=m["innings"]
        contexts.append([m["match_id"],m["date"],m["venue"],first["team"],chase["team"],first["total"]+1,m["winner"]])
        for inn,other in ((first,chase["team"]),(chase,first["team"])):
            t=inn["team"]
            def key(t,name):
                alias=load_series()["squads"][t][name]
                found=[k for k in active if k[0]==t and names[k]==alias]
                assert len(found)==1,(t,name,alias,found)
                return found[0]
            for name,runs,balls in inn["bat"]:
                for accumulator in (players,recent):
                    x=accumulator[key(t,name)];x[0]+=runs;x[1]+=balls;x[2]+=1
            for name,balls,runs,wickets in inn["bowl"]:
                for accumulator in (players,recent):
                    x=accumulator[key(other,name)];x[3]+=wickets;x[4]+=balls;x[5]+=runs
    battles = pd.DataFrame([[bk[0],wk[0],names[bk],names[wk],*v] for (bk,wk),v in pair.items() if bk in active and wk in active and (v[1]>0 or v[2]>0)],columns=PAIR_COLUMNS)
    # Preserve active player records across their entire archived international careers.
    career = pd.DataFrame([[t,uid,names[(t,uid)],*players[(t,uid)]] for t,uid in sorted(active)],columns=["team","player_id","player","runs","balls_faced","innings","wickets","legal_balls","runs_conceded"])
    recent_frame=pd.DataFrame([[t,uid,names[(t,uid)],*recent[(t,uid)]] for t,uid in sorted(active)],columns=career.columns)
    result = pd.DataFrame(results,columns=RESULT_COLUMNS).sort_values(["date","match_id"])
    context = pd.DataFrame(contexts,columns=CONTEXT_COLUMNS).sort_values(["date","match_id"])
    assert result.match_id.is_unique and context.match_id.is_unique
    assert set(context.match_id) <= set(result.match_id)
    assert (battles.first_date<=battles.last_date).all()
    assert not battles.duplicated(["batting_team","bowling_team","batter","bowler"]).any()
    assert (battles.dismissals<=battles.matches).all()  # A batter can only be out once per T20I.
    assert result.date.max() < str(TARGET)
    for filename,frame,sort in [
        ("career_battles.csv.gz",battles,["batting_team","bowling_team","batter","bowler"]),
        ("career_players.csv.gz",career,["team","player"]),
        ("career_recent_players.csv.gz",recent_frame,["team","player"]),
        ("career_results.csv.gz",result,["date","match_id"]),
        ("career_context.csv.gz",context,["date","match_id"])]:
        frame.sort_values(sort).to_csv(PROCESSED / filename,index=False,compression={"method":"gzip","mtime":0})
    meta = {"source":SOURCE, "archive_sha256":hashlib.sha256(Path(archive).read_bytes()).hexdigest(),"cutoff_exclusive":str(TARGET),"archive_matches":len(seen_ids)-len(imported),"cricbuzz_delivery_matches":len(imported),"cricbuzz_export_sha256":hashlib.sha256(Path(cricbuzz_export).read_bytes()).hexdigest() if cricbuzz_export else None,"first_date":min(seen_dates),"last_archive_date":max(seen_dates),"last_result_date":result.date.max(),"matches_with_deliveries":flags["matches_with_deliveries"],"decisive_results_including_supplements":len(result),"scorecard_only_results":int((~result.source.isin(["Cricsheet","Cricbuzz licensed export"])).sum()),"full_innings_context_matches":len(context),"career_battle_rows_active_players":len(battles),"battle_rows_12_plus_balls":int((battles.balls>=12).sum()),"battle_rows_24_plus_balls":int((battles.balls>=24).sum()),"all_pair_keys_before_active_filter":len(pair),"active_players":len(career),"regulation_balls_faced":raw_balls,"regulation_batter_runs":raw_runs,"credited_dismissals":raw_outs,"years":dict(sorted(years.items())),"matches_by_team":dict(sorted(team_coverage.items())),"excluded":dict(flags),"notes":"All published official men's T20Is before the cutoff; player battles restricted to players with recorded 2026 international activity, with all their archived T20I encounters retained. Super overs excluded. No franchise or ODI deliveries. Scorecard-only supplements enrich results and career totals where verified, but cannot supply battles. Cricsheet withholds Afghanistan; authorized Cricbuzz exports are optional and are counted separately. Early/latest coverage may remain incomplete."}
    (PROCESSED/"career_evidence.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps({k:v for k,v in meta.items() if k not in {"years","matches_by_team"}},indent=2))

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--cricbuzz-export",type=Path)
    a=p.parse_args()
    build(a.archive,a.cricbuzz_export)
