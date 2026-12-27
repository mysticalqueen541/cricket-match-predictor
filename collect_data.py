"""ESPN men's T20I annual results importer; optional explicit Cricsheet fallback."""
import argparse
import io
import json
import re
import time
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
from config import RAW, PROCESSED, START, CUTOFF, MATCHES

FIELDS = ["date", "team_a", "team_b", "winner", "venue", "source", "match_id"]
ALIASES = {"usa": "United States of America", "united states": "United States of America",
           "uae": "United Arab Emirates", "u.a.e.": "United Arab Emirates",
           "hong kong china": "Hong Kong", "hong kong, china": "Hong Kong",
           "p.n.g.": "Papua New Guinea", "png": "Papua New Guinea"}
VENUE_ALIASES = {"mca stadium": "Pune", "maharashtra cricket association stadium": "Pune",
                 "maharashtra cricket association stadium, pune": "Pune",
                 "subrata roy sahara stadium": "Pune", "pune": "Pune"}
NO_RESULT = {"", "-", "–", "—", "no result", "tied", "tie", "abandoned", "cancelled", "nan", "n/r", "draw", "drawn"}

def team(s):
    s = " ".join(str(s).strip().split())
    return ALIASES.get(s.casefold(), s)

def venue(s):
    s = " ".join(str(s).strip().split())
    return VENUE_ALIASES.get(s.casefold(), s)

def source_url(year, legacy=False):
    if legacy:
        return f"https://stats.espncricinfo.com/ci/engine/records/team/match_results.html?class=3;id={year};type=year"
    return f"https://www.espncricinfo.com/records/year/team-match-results/{year}-{year}/twenty20-internationals-3"

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "CricketResearchProject/1.0"})
    with urllib.request.urlopen(req, timeout=25) as response:
        return response.read()

def parse_espn(html, source):
    for table in pd.read_html(io.StringIO(html)):
        table.columns = [" ".join(str(x).strip() for x in c if not str(x).startswith("Unnamed")).strip()
                         if isinstance(c, tuple) else str(c).strip() for c in table.columns]
        names = {c.lower(): c for c in table.columns}
        required = {"team 1", "team 2", "winner", "ground", "match date"}
        if not required.issubset(names):
            continue
        out = pd.DataFrame({
            "date": table[names["match date"]],
            "team_a": table[names["team 1"]],
            "team_b": table[names["team 2"]],
            "winner": table[names["winner"]],
            "venue": table[names["ground"]],
            "source": source,
            "match_id": table[names["scorecard"]].astype(str) if "scorecard" in names else "",
        })
        return out
    raise ValueError("No ESPN results table found (expected Team 1, Team 2, Winner, Ground, Match Date).")

def cricsheet_frame(path):
    rows = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            obj = json.loads(z.read(name))
            info = obj.get("info", {})
            if info.get("gender") != "male" or not (info.get("match_type") == "IT20" or (info.get("match_type") == "T20" and info.get("team_type") == "international" and info.get("match_type_number") is not None)):
                continue
            teams, dates = info.get("teams", []), info.get("dates", [])
            if len(teams) != 2 or not dates:
                continue
            outcome = info.get("outcome", {})
            rows.append({"date": max(dates), "team_a": teams[0], "team_b": teams[1],
                         "winner": outcome.get("winner", outcome.get("eliminator", "")),
                         "venue": info.get("city") or info.get("venue", ""),
                         "source": "Cricsheet", "match_id": Path(name).stem})
    return pd.DataFrame(rows, columns=FIELDS)

def clean(frame):
    missing = set(FIELDS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    f = frame[FIELDS].copy().fillna("")
    counts = {"input": len(f)}
    f["date"] = pd.to_datetime(f["date"], format="mixed", errors="coerce").dt.date
    counts["invalid_date"] = int(f.date.isna().sum())
    f = f[f.date.notna()].copy()
    in_scope = (f.date >= START) & (f.date <= CUTOFF)
    counts["outside_scope"] = int((~in_scope).sum())
    f = f[in_scope].copy()
    for col in ["team_a", "team_b", "winner"]:
        f[col] = f[col].map(team)
    f["venue"] = f["venue"].map(venue)
    f["source"] = f["source"].astype(str).str.strip()
    f["match_id"] = f["match_id"].astype(str).str.strip()
    no_result = f.winner.str.casefold().isin(NO_RESULT)
    counts["no_decisive_winner"] = int(no_result.sum())
    f = f[~no_result].copy()
    valid = ((f.winner == f.team_a) | (f.winner == f.team_b)) & (f.team_a != f.team_b)
    valid &= f.team_a.ne("") & f.team_b.ne("") & f.venue.ne("") & f.source.ne("")
    counts["invalid_rows"] = int((~valid).sum())
    if counts["invalid_rows"] or counts["invalid_date"]:
        raise ValueError(f"Review malformed/unknown-winner rows before importing: {counts}")
    # Normalize team order for duplicate checks and consistent modeling.
    pair = f.apply(lambda r: sorted([r.team_a, r.team_b]), axis=1)
    if not f.empty:
        f["team_a"] = pair.map(lambda x: x[0])
        f["team_b"] = pair.map(lambda x: x[1])
    # Scorecard identifiers distinguish genuine same-day doubleheaders.
    # If any ID is missing, ambiguous same-day fixtures must be reviewed.
    fixture = ["date", "team_a", "team_b", "venue"]
    f["_id"] = f.match_id.str.replace(r"\s+", "", regex=True).str.lower()
    for _, group in f.groupby(fixture, sort=False):
        if len(group) > 1 and group._id.eq("").any():
            raise ValueError("Ambiguous same-day duplicate with missing match_id; provide a unique scorecard ID.")
    key = fixture + ["_id"]
    if (f.groupby(key).winner.nunique() > 1).any():
        raise ValueError("Conflicting winners for the same match; review the raw data.")
    counts["duplicate_rows"] = int(f.duplicated(key).sum())
    f = f.drop_duplicates(key).drop(columns="_id").sort_values(["date", "team_a", "team_b", "match_id"])
    counts["retained"] = len(f)
    return f.reset_index(drop=True), counts

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="method", required=True)
    a = sub.add_parser("espn")
    a.add_argument("--legacy", action="store_true")
    a.add_argument("--html-dir", type=Path, help="Offline directory containing 2022.html ... 2026.html")
    a.add_argument("--allow-partial", action="store_true")
    b = sub.add_parser("csv")
    b.add_argument("path", type=Path, help="CSV using the documented schema; do not mix data sources")
    c = sub.add_parser("cricsheet")
    c.add_argument("zip", type=Path, help="Manually downloaded men's T20I JSON ZIP")
    args = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    errors = {}
    if args.method == "espn":
        frames = []
        for year in range(START.year, CUTOFF.year + 1):
            url = source_url(year, args.legacy)
            print(f"Reading {year}: {url}", flush=True)
            try:
                if args.html_dir:
                    content = (args.html_dir / f"{year}.html").read_bytes()
                else:
                    content = fetch(url)
                    (RAW / f"{year}.html").write_bytes(content)
                    time.sleep(2)
                frame = parse_espn(content.decode("utf-8", errors="replace"), url)
                parsed = pd.to_datetime(frame.date, format="mixed", errors="coerce")
                if parsed.isna().any() or not parsed.dt.year.eq(year).all():
                    raise ValueError(f"Unexpected dates for year {year}")
                frames.append(frame)
            except Exception as exc:
                errors[str(year)] = str(exc)
                print(f"FAILED {year}: {exc}", flush=True)
                # No retries/proxy workarounds for forbidden automated access.
                if not args.html_dir and isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 429):
                    print("Access restricted: use permitted saved HTML/CSV instead.")
                    break
        if not frames or (errors and not args.allow_partial):
            raise SystemExit("No dataset written: ESPN collection incomplete. Use offline import or explicit fallback.")
        raw = pd.concat(frames, ignore_index=True)
    elif args.method == "csv":
        raw = pd.read_csv(args.path, dtype=str, keep_default_na=False)
    else:
        raw = cricsheet_frame(args.zip)
    if raw.empty:
        raise SystemExit("No actual match rows found.")
    cleaned, counts = clean(raw)
    if cleaned.empty:
        raise SystemExit("No valid decisive matches retained.")
    raw.to_csv(RAW / "imported_matches.csv", index=False)
    cleaned.to_csv(MATCHES, index=False)
    report = {"method": args.method, "sources": sorted(cleaned.source.unique().tolist()),
              "errors": errors, "counts": counts, "min_date": str(cleaned.date.min()),
              "max_date": str(cleaned.date.max()), "year_counts": {str(k): int(v) for k, v in cleaned.date.map(lambda x:x.year).value_counts().sort_index().items()},
              "coverage_note": "Import success does not prove all matches are present; compare source coverage and latest series results."}
    (PROCESSED / "data_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {MATCHES}")

if __name__ == "__main__":
    main()
