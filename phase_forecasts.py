"""Pre-match first-innings powerplay runs/wickets and sixes forecasts.

Offline training: python phase_forecasts.py /path/to/t20s_male_json.zip
Runtime inference uses the saved coefficients, not scikit-learn.
"""
import argparse
from collections import defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from config import PROCESSED, ARTIFACTS, TARGET
from collect_data import team, venue

DATA = PROCESSED / "phase_history.csv.gz"
MODEL = ARTIFACTS / "phase_forecasts.json"
METRICS = ["powerplay_runs","powerplay_wickets","innings_sixes"]
FEATURES = ["batting_recent","opposition_recent","venue_recent","global_recent"]
NON_DISMISSALS = {"retired hurt", "retired not out"}

def phase_row(mid, obj):
    info = obj["info"]
    if info.get("gender")!="male" or not (info.get("match_type")=="IT20" or (info.get("match_type")=="T20" and info.get("team_type")=="international" and info.get("match_type_number") is not None)):
        return None
    day=max(info["dates"])
    if day>=str(TARGET) or info.get("overs")!=20:
        return None
    outcome=info["outcome"]
    innings=[i for i in obj.get("innings",[]) if not i.get("super_over")]
    if len(innings)!=2 or outcome.get("method") or outcome.get("eliminator") or outcome.get("result")=="tie" or not outcome.get("winner"):
        return None
    first,chase=innings
    target=chase.get("target",{})
    if target.get("overs",20)!=20:
        return None
    ovs=first.get("overs",[])
    all_d=[d for o in ovs for d in o.get("deliveries",[])]
    total=sum(d["runs"]["total"] for d in all_d)+sum(first.get("penalty_runs",{}).values())
    if target.get("runs",total+1)!=total+1 or first.get("penalty_runs"):
        return None
    pp=[d for o in ovs if o["over"]<6 for d in o.get("deliveries",[])]
    legal=sum(not ("wides" in d.get("extras",{}) or "noballs" in d.get("extras",{})) for d in pp)
    if legal!=36:
        return None
    runs=sum(d["runs"]["total"] for d in pp)
    wickets=sum(w["kind"] not in NON_DISMISSALS for d in pp for w in d.get("wickets",[]))
    sixes=sum(d["runs"]["batter"]==6 and not d["runs"].get("non_boundary",False) for d in all_d)
    if not 0<=wickets<=10 or runs>total:
        raise ValueError(f"Invalid phase score: {mid}")
    return [mid,day,team(first["team"]),team(chase["team"]),venue(info.get("city") or info.get("venue","")),runs,wickets,sixes]

def extract(archive, cricbuzz=None):
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for file in z.namelist():
            if file.endswith(".json"):
                row=phase_row(Path(file).stem,json.loads(z.read(file)))
                if row: rows.append(row)
    if cricbuzz:
        from cricbuzz_import import load_verified_export
        # Prevent overlap with every recorded archive fixture, not just phase rows.
        export=load_verified_export(cricbuzz, archive)
        for mid,obj in export.items():
            row=phase_row(mid,obj)
            if row: rows.append(row)
    df=pd.DataFrame(rows,columns=["match_id","date","batting","bowling","venue",*METRICS]).sort_values(["date","match_id"])
    assert df.match_id.is_unique and (df.date<str(TARGET)).all()
    df.to_csv(DATA,index=False,compression={"method":"gzip","mtime":0})
    return df

class History:
    def __init__(self):
        self.bat=defaultdict(lambda:deque(maxlen=20))
        self.bowl=defaultdict(lambda:deque(maxlen=20))
        self.venue=defaultdict(lambda:deque(maxlen=30))
        self.global_=deque(maxlen=250)

    def snapshot(self,a,b,venue):
        baseline=np.mean(self.global_,axis=0) if self.global_ else np.array([43.,1.7,5.])
        def shrink(seq):
            return (np.sum(seq,axis=0)+5*baseline)/(len(seq)+5) if seq else baseline
        return np.stack([shrink(self.bat[a]),shrink(self.bowl[b]),shrink(self.venue[venue]),baseline],axis=1)
    def add(self,r):
        vals=np.array([getattr(r,m) for m in METRICS],dtype=float)
        self.bat[r.batting].append(vals); self.bowl[r.bowling].append(vals)
        self.venue[r.venue].append(vals); self.global_.append(vals)

def construct(df):
    h=History(); rows=[]
    for day,g in df.groupby("date",sort=True):
        # Same-day matches are held back until all features have been calculated.
        for r in g.itertuples(index=False):
            x=h.snapshot(r.batting,r.bowling,r.venue)
            rows.append((day,x,np.array([getattr(r,m) for m in METRICS]),min(len(h.bat[r.batting]),len(h.bowl[r.bowling]))>=5))
        for r in g.itertuples(index=False):
            h.add(r)
    return rows,h

def data_hash():
    return hashlib.sha256(gzip.decompress(DATA.read_bytes())).hexdigest()

def _predict(m,x):
    if m["method"]=="global_baseline":
        p=x[...,3]
    else:
        p=((x-np.array(m["mean"]))/np.array(m["scale"]))@np.array(m["coef"])+m["intercept"]
    return np.clip(p,0,10) if m["metric"]=="powerplay_wickets" else np.maximum(p,0)

def train(df):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error
    rows,h=construct(df)
    dates=np.array([r[0] for r in rows]); X=np.stack([r[1] for r in rows]); y=np.stack([r[2] for r in rows]);eligible=np.array([r[3] for r in rows])
    train=(dates>="2022-01-01")&(dates<"2025-01-01")&eligible
    val=(dates>="2025-01-01")&(dates<"2026-01-01")&eligible
    test=(dates>="2026-01-01")&eligible
    assert min(train.sum(),val.sum(),test.sum())>100
    obj={"data_sha256":data_hash(),"cutoff":str(TARGET),"matches":len(df),"train":int(train.sum()),"validation":int(val.sum()),"test":int(test.sum()),"models":{}}
    for j,metric in enumerate(METRICS):
        x=X[:,j,:]; target=y[:,j]
        scaler=StandardScaler().fit(x[train])
        ridge=Ridge(alpha=10).fit(scaler.transform(x[train]),target[train])
        m={"metric":metric,"method":"ridge","features":FEATURES,"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"coef":ridge.coef_.tolist(),"intercept":float(ridge.intercept_)}
        # Model selection on validation only.
        if mean_absolute_error(target[val],_predict(m,x[val]))>mean_absolute_error(target[val],x[val,3]):
            m={"metric":metric,"method":"global_baseline"}
        val_pred=_predict(m,x[val]); test_pred=_predict(m,x[test])
        radius=float(np.quantile(np.abs(target[val]-val_pred),.8,method="higher"))
        m.update(radius=radius,validation_mae=float(mean_absolute_error(target[val],val_pred)),test_mae=float(mean_absolute_error(target[test],test_pred)),test_baseline_mae=float(mean_absolute_error(target[test],x[test,3])),test_interval_coverage=float(np.mean(np.abs(target[test]-test_pred)<=radius)))
        obj["models"][metric]=m
    MODEL.write_text(json.dumps(obj,indent=2)+"\n")
    print(json.dumps(obj,indent=2))
    return obj,h

def load_phase_forecasts():
    model=json.loads(MODEL.read_text())
    if model["data_sha256"]!=data_hash() or model["cutoff"]!=str(TARGET):
        raise ValueError("Phase model/data mismatch")
    df=pd.read_csv(DATA,dtype={"match_id":str})
    if (df.date>=str(TARGET)).any() or df.match_id.duplicated().any():
        raise ValueError("Invalid phase data")
    _,history=construct(df)
    return model,history

def phase_prediction(model,h,a,b,ground):
    if min(len(h.bat[a]),len(h.bowl[b]))<5:
        return None
    x=h.snapshot(a,b,ground)
    result={}
    for i,m in enumerate(METRICS):
        mod=model["models"][m]; p=float(_predict(mod,x[i]))
        lo=max(0,p-mod["radius"]); hi=p+mod["radius"]
        if m=="powerplay_wickets": hi=min(10,hi)
        result[m]=(p,lo,hi)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path,nargs="?");p.add_argument("--cricbuzz-export",type=Path);p.add_argument("--from-processed",action="store_true");a=p.parse_args()
    if a.from_processed:
        train(pd.read_csv(DATA,dtype={"match_id":str}))
    elif a.archive:
        train(extract(a.archive,a.cricbuzz_export))
    else:
        p.error("Provide an archive or --from-processed")
