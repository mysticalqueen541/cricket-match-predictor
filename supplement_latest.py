"""Add two verified BCCI scorecards missing from the Cricsheet archive."""
import json
import pandas as pd
from config import MATCHES, RAW, PROCESSED
from collect_data import clean
SUPPLEMENT = [
    ["2026-12-22","India","Sri Lanka","India","Rajkot","https://www.bcci.tv/matches/18d813c0-a7e3-42dd-a3a2-382251cc41ee/india-vs-sri-lanka/scorecard","BCCI-237265"],
    ["2026-12-24","India","Sri Lanka","India","Cuttack","https://www.bcci.tv/matches/0a730b9a-7b9e-4b07-a4d8-8a1986606856/india-vs-sri-lanka/scorecard","BCCI-237266"],
]
def main():
    match=pd.read_csv(MATCHES,dtype=str,keep_default_na=False)
    new=pd.DataFrame(SUPPLEMENT,columns=match.columns)
    for row in new.itertuples(index=False):
        pair=(match.date==row.date)&(((match.team_a==row.team_a)&(match.team_b==row.team_b))|((match.team_a==row.team_b)&(match.team_b==row.team_a)))
        if pair.any():
            raise SystemExit("Match already included. Do not blindly merge sources.")
    new.to_csv(RAW/"bcci_verified_supplement.csv",index=False)
    result,counts=clean(pd.concat([match,new],ignore_index=True))
    result.to_csv(MATCHES,index=False)
    quality=json.loads((PROCESSED/"data_quality.json").read_text())
    quality["base_archive_counts"]=quality.pop("counts")
    quality["counts"]=counts
    quality["sources"]=sorted(result.source.unique().tolist())
    quality["year_counts"]={str(k):int(v) for k,v in result.date.map(lambda d:d.year).value_counts().sort_index().items()}
    quality["max_date"]=str(result.date.max())
    quality["supplement"]="Two official BCCI scorecards not in Cricsheet: 22 and 24 December 2026."
    quality["coverage_warnings"]=["Cricsheet withholds Afghanistan matches and may miss other matches; data is not a complete official schedule.", "Cricsheet export ends 21 December 2026; only the two verified India–Sri Lanka matches were added after that date."]
    (PROCESSED/"data_quality.json").write_text(json.dumps(quality,indent=2))
    print("Combined",len(result),"actual matches.")
if __name__=="__main__":main()
