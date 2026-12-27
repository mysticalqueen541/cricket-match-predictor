import hashlib
import json
import pandas as pd
from config import *
from collect_data import clean, team, venue
from features import *

def load():
    import joblib
    if not BUNDLE.exists() or not MATCHES.exists():
        raise FileNotFoundError("Import real matches and run train_model.py first.")
    # Only load joblib files you generated locally (pickle can execute code).
    bundle=joblib.load(BUNDLE)
    if hashlib.sha256(MATCHES.read_bytes()).hexdigest()!=bundle["report"]["data_sha256"]:
        raise ValueError("Data changed since training. Retrain before predicting.")
    matches,_=clean(pd.read_csv(MATCHES,dtype=str,keep_default_na=False))
    return bundle,matches

def prediction(bundle,matches,a=TEAM_A,b=TEAM_B,ground=VENUE):
    a,b,ground=team(a),team(b),venue(ground)
    if a==b: raise ValueError("Choose two different teams.")
    _,state=build_features(matches,before=TARGET)
    if not state.experience[a] or not state.experience[b]:
        raise ValueError("Both teams must have actual match history.")
    values=state.snapshot(a,b,ground,TARGET)
    x=pd.DataFrame([values],columns=FEATURES)
    # Batch the original forecast and all neutral-feature comparisons.
    # A single symmetric batch replaces eighteen small model calls.
    scenarios=[x]
    for feature in SIGNED:
        changed=x.copy()
        changed[feature]=0
        scenarios.append(changed)
    probabilities=symmetric_proba(bundle["model"],pd.concat(scenarios,ignore_index=True))
    p=float(probabilities[0])
    explanations=[{"feature":feature,"value":values[feature],"probability_change_pp":100*(p-float(neutral))}
                  for feature,neutral in zip(SIGNED,probabilities[1:])]
    return {"data_sha256":bundle.get("report",{}).get("data_sha256"),"selected_model":bundle.get("report",{}).get("selected_model"),"team_a":a,"team_b":b,"venue":ground,"date":str(TARGET),"probability_a":p,"probability_b":1-p,
            "elo_probability_a":elo_probability(values["elo_diff"]),"features":values,
            "team_a_elo":state.elo[a],"team_b_elo":state.elo[b],
            "team_a_matches":state.experience[a],"team_b_matches":state.experience[b],
            "venue_a_matches":state.venue_count[(a,ground)],"venue_b_matches":state.venue_count[(b,ground)],
            "explanations":explanations}

if __name__=="__main__":
    bundle,matches=load()
    print(json.dumps(prediction(bundle,matches),indent=2))
