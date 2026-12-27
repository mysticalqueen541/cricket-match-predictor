"""Train candidate models; select by validation log loss; evaluate once on chronological test."""
import argparse
import hashlib
import json
from datetime import date
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
from sklearn.base import clone
from config import *
from collect_data import clean
from features import *

def models(skip_xgboost=False):
    candidates = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000,random_state=SEED)),
        "Random Forest": RandomForestClassifier(n_estimators=350,max_depth=6,min_samples_leaf=12,random_state=SEED,n_jobs=-1)}
    if not skip_xgboost:
        from xgboost import XGBClassifier
        candidates["XGBoost"] = XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.04,subsample=.85,colsample_bytree=.9,reg_lambda=5,eval_metric="logloss",random_state=SEED,n_jobs=4)
    return candidates
def scores(y,p):
    return {"accuracy": float(accuracy_score(y,p>=.5)), "log_loss": float(log_loss(y,p,labels=[0,1])),
            "brier": float(brier_score_loss(y,p)), "roc_auc": float(roc_auc_score(y,p)) if len(set(y))==2 else None,
            "n": len(y)}
def baseline(x):
    return x.elo_diff.map(elo_probability).to_numpy()

def train(matches, candidates, min_split=30):
    f, state = build_features(matches, before=TARGET)
    if f.empty:
        raise ValueError("No training data.")
    d = f.date
    parts = {"train": f[(d>=TRAIN_START)&(d<VALID_START)],
             "validation": f[(d>=VALID_START)&(d<TEST_START)],
             "test": f[(d>=TEST_START)&(d<TARGET)]}
    for name, part in parts.items():
        if len(part)<min_split or part.target.nunique()<2:
            raise ValueError(f"{name} has insufficient matches or classes ({len(part)} rows); collect complete data.")
    def xy(part):
        return part[FEATURES], part.target
    x,y=xy(parts["train"])
    xv,yv=xy(parts["validation"])
    xt,yt=xy(parts["test"])
    xa,ya=augment(x,y)
    fitted, metrics = {}, []
    for name, model in candidates.items():
        print("Training",name,flush=True)
        model.fit(xa,ya)
        fitted[name]=model
        metrics.append({"model":name,"split":"validation",**scores(yv,symmetric_proba(model,xv))})
    metrics.append({"model":"Elo baseline","split":"validation",**scores(yv,baseline(xv))})
    # Choose among ML candidates only; compare with Elo independently.
    best=min((r for r in metrics if r["model"] in fitted),key=lambda r:r["log_loss"])["model"]
    for name,model in fitted.items():
        metrics.append({"model":name,"split":"test",**scores(yt,symmetric_proba(model,xt))})
    metrics.append({"model":"Elo baseline","split":"test",**scores(yt,baseline(xt))})
    chosen=fitted[best]
    p=symmetric_proba(chosen,xt)
    test_predictions=parts["test"][["date","team_a","team_b","winner","target"]].copy()
    test_predictions["probability_a"]=p
    test_predictions["elo_probability_a"]=baseline(xt)
    # Permutation importance on untouched test rows; descriptive, not used to select.
    rng=np.random.default_rng(SEED)
    base=log_loss(yt,p,labels=[0,1])
    importance=[]
    for feature in FEATURES:
        deltas=[]
        for _ in range(12):
            shuffled=xt.copy()
            shuffled[feature]=rng.permutation(shuffled[feature].to_numpy())
            deltas.append(log_loss(yt,symmetric_proba(chosen,shuffled),labels=[0,1])-base)
        importance.append({"feature":feature,"log_loss_increase":float(np.mean(deltas)),
                           "std":float(np.std(deltas))})
    # Refit after evaluation on all eligible rows (warmup 2022 still excluded as labels).
    final=clone(chosen)
    eligible=f[f.date>=TRAIN_START]
    xf,yf=augment(eligible[FEATURES],eligible.target)
    final.fit(xf,yf)
    return f, final, best, pd.DataFrame(metrics), pd.DataFrame(importance), test_predictions

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acknowledge-incomplete",action="store_true",help="Allow training on known partial coverage (reported in dashboard)")
    parser.add_argument("--skip-xgboost",action="store_true",help="Use LR and RF when XGBoost is unavailable; clearly disclose this limitation.")
    args=parser.parse_args()
    if not MATCHES.exists():
        raise SystemExit("No imported matches.csv. Run collect_data.py first.")
    raw=pd.read_csv(MATCHES,dtype=str,keep_default_na=False)
    matches, _=clean(raw)
    if matches.empty: raise SystemExit("No eligible matches.")
    years=set(matches.date.map(lambda d:d.year))
    latest={t: max(matches.loc[(matches.team_a==t)|(matches.team_b==t),"date"],default=date.min) for t in [TEAM_A,TEAM_B]}
    quality_path=PROCESSED/"data_quality.json"
    quality=json.loads(quality_path.read_text()) if quality_path.exists() else {}
    warnings=[]
    if years!=set(range(2022,2027)): warnings.append("Missing calendar years.")
    if any(d<date(2026,12,24) for d in latest.values()): warnings.append("India or Sri Lanka history missing the recent 24 Dec fixture.")
    pair = matches[((matches.team_a==TEAM_A)&(matches.team_b==TEAM_B)) | ((matches.team_a==TEAM_B)&(matches.team_b==TEAM_A))]
    for expected_date in [date(2026,12,22),date(2026,12,24)]:
        if expected_date not in set(pair.date):
            warnings.append(f"Expected India–Sri Lanka series match on {expected_date} missing; verify against scorecard.")
    if quality.get("errors"): warnings.append("Collector recorded failed years.")
    if not quality: warnings.append("Data provenance report missing.")
    if warnings and not args.acknowledge_incomplete:
        raise SystemExit(" ".join(warnings)+" Review source coverage, or explicitly pass --acknowledge-incomplete.")
    f, model, best, metrics, importance, predictions=train(matches,models(args.skip_xgboost))
    PROCESSED.mkdir(exist_ok=True,parents=True)
    ARTIFACTS.mkdir(exist_ok=True,parents=True)
    f.to_csv(PROCESSED/"features.csv",index=False)
    metrics.to_csv(ARTIFACTS/"metrics.csv",index=False)
    importance.to_csv(ARTIFACTS/"importance.csv",index=False)
    predictions.to_csv(ARTIFACTS/"test_predictions.csv",index=False)
    report={"selected_model":best,"selection_rule":"lowest validation log loss among ML candidates",
            "data_sha256":hashlib.sha256(MATCHES.read_bytes()).hexdigest(),
            "cutoff":str(CUTOFF),"min_date":str(matches.date.min()),"max_date":str(matches.date.max()),
            "match_count":len(matches),"sources":sorted(matches.source.unique().tolist()),
            "latest_target_matches":{k:str(v) for k,v in latest.items()},"warnings":warnings + quality.get("coverage_warnings",[]) + (["XGBoost not evaluated: package unavailable during this run."] if args.skip_xgboost else []),
            "coverage_note":"Completeness is not guaranteed; audit annual counts and scorecards.",
            "split_dates":{"warmup":"2022","train":"2023–2025","validation":"2026 Jan–Jun","test":"2026 Jul–26 Dec"},
            "test_note":"Test metrics are from frozen training-period estimators; final estimator refitted on all eligible data."}
    if best == "XGBoost":
        native_path=ARTIFACTS/"model.ubj"
        model.get_booster().save_model(str(native_path))
        report["native_model_sha256"]=hashlib.sha256(native_path.read_bytes()).hexdigest()
    joblib.dump({"model":model,"report":report,"features":FEATURES,"metrics":metrics,"importance":importance,
                 "test_predictions":predictions},BUNDLE)
    (ARTIFACTS/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    from predict import prediction
    forecast=prediction({"model":model,"report":report},matches)
    (ARTIFACTS/"prediction.json").write_text(json.dumps(forecast,indent=2),encoding="utf-8")
    print(metrics.to_string(index=False))
    print("Selected:",best,"| Bundle:",BUNDLE)
if __name__=="__main__":
    main()
