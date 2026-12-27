"""Leakage-free first innings and target chase models; no model fitting at startup."""
import hashlib,json,gzip
from collections import defaultdict,deque
from datetime import date
import numpy as np
import pandas as pd
from config import PROCESSED,ARTIFACTS,TARGET,MATCHES,RAW,TRAIN_START,VALID_START,TEST_START
from features import State

SCORE=["bat_recent","opp_conceded","ground_recent","overall_recent","elo_diff","form10_diff"]
CHASE=SCORE+["target","target_vs_recent"]
PATH=ARTIFACTS/"extra_forecasts.json"

def file_hash(path):
    return hashlib.sha256(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes()).hexdigest()

def source_hashes():
    return {str(p.name):file_hash(p) for p in [MATCHES,PROCESSED/"match_context.csv.gz",PROCESSED/"player_leaders_2026.csv",PROCESSED/"venue_context.csv",PROCESSED/"team_innings_record.csv",RAW/"december_series_scorecards.json"]}

def context_data(matches):
    from series_supplement import merge_series
    paths=["player_leaders_2026.csv","venue_context.csv","team_innings_record.csv","match_context.csv.gz"]
    _,_,_,ctx=merge_series(matches,*[pd.read_csv(PROCESSED/p) for p in paths])
    ctx["date"]=pd.to_datetime(ctx.date).dt.date
    ctx["match_id"]=ctx.match_id.astype(str)
    by_id=matches.set_index("match_id")
    if ctx.match_id.duplicated().any() or not ctx.match_id.isin(by_id.index).all() or (ctx.date>=TARGET).any():
        raise ValueError("Invalid source scorecard records.")
    for r in ctx.itertuples(index=False):
        m=by_id.loc[r.match_id]
        if m.date!=r.date or m.venue!=r.venue or m.winner!=r.winner or {m.team_a,m.team_b}!={r.batting_first,r.chasing}:
            raise ValueError("Scorecard mismatch: "+r.match_id)
    return ctx

class History:
    def __init__(self):
        self.team=State()
        self.bat=defaultdict(lambda:deque(maxlen=20))
        self.bowl=defaultdict(lambda:deque(maxlen=20))
        self.ground=defaultdict(lambda:deque(maxlen=30))
        self.all=deque(maxlen=200)
    def snapshot(self,a,b,venue,day,target=None):
        overall=float(np.mean(self.all)) if self.all else 150.
        def shrink(seq,k=5): return (sum(seq)+k*overall)/(len(seq)+k)
        z=self.team.snapshot(a,b,venue,day)
        vals=dict(bat_recent=shrink(self.bat[a]),opp_conceded=shrink(self.bowl[b]),ground_recent=shrink(self.ground[venue]),overall_recent=overall,elo_diff=z["elo_diff"],form10_diff=z["form10_diff"])
        if target is not None:
            vals.update(target=float(target),target_vs_recent=float(target)-vals["bat_recent"])
        return vals
    def add(self,r):
        total=int(r.target)-1
        self.bat[r.batting_first].append(total)
        self.bowl[r.chasing].append(total)
        self.ground[r.venue].append(total)
        self.all.append(total)

def construct(matches,context=None):
    ctx=context_data(matches) if context is None else context
    history=History(); rows=[]
    groups={d:g for d,g in ctx.groupby("date")}
    for day,g in matches.sort_values(["date","team_a","team_b","match_id"]).groupby("date",sort=True):
        if day>=TARGET: break
        cg=groups.get(day)
        if cg is not None:
            for r in cg.sort_values("match_id").itertuples(index=False):
                vals=history.snapshot(r.batting_first,r.chasing,r.venue,day,r.target)
                rows.append(dict(date=day,match_id=r.match_id,score=r.target-1,chase_win=int(r.winner==r.chasing),**vals))
            for r in cg.sort_values("match_id").itertuples(index=False): history.add(r)
        history.team.update_date(g)
    return pd.DataFrame(rows),history

def fit_extras():
    from sklearn.linear_model import Ridge,LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error,log_loss,accuracy_score
    from dashboard_data import load_dashboard_data
    matches=load_dashboard_data()["matches"]
    frame,h=construct(matches)
    train=frame[(frame.date>=TRAIN_START)&(frame.date<VALID_START)]
    valid=frame[(frame.date>=VALID_START)&(frame.date<TEST_START)]
    test=frame[frame.date>=TEST_START]
    out={"hashes":source_hashes(),"cutoff":str(TARGET),"rows":len(frame),"splits":{"train":len(train),"validation":len(valid),"test":len(test)}}
    for name,cols,y,est in [("score",SCORE,"score",Ridge(alpha=10)),("order",SCORE,"chase_win",LogisticRegression(C=1,max_iter=1000)),("chase",CHASE,"chase_win",LogisticRegression(C=1,max_iter=1000))]:
        scaler=StandardScaler().fit(train[cols]); est.fit(scaler.transform(train[cols]),train[y])
        p=lambda d: est.predict(scaler.transform(d[cols])) if name=="score" else est.predict_proba(scaler.transform(d[cols]))[:,1]
        obj={"features":cols,"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"coef":est.coef_.reshape(-1).tolist(),"intercept":float(np.asarray(est.intercept_).reshape(-1)[0])}
        if name=="score":
            residual=np.abs(valid[y].to_numpy()-p(valid))
            radius=float(np.quantile(residual,.8,method="higher"))
            obj.update(radius=radius,validation_mae=float(mean_absolute_error(valid[y],p(valid))),test_mae=float(mean_absolute_error(test[y],p(test))),test_interval_coverage=float(np.mean(np.abs(test[y].to_numpy()-p(test))<=radius)),test_baseline_mae=float(mean_absolute_error(test[y],test.overall_recent)))
        else:
            obj.update(validation_log_loss=float(log_loss(valid[y],p(valid))),test_log_loss=float(log_loss(test[y],p(test))),test_accuracy=float(accuracy_score(test[y],p(test)>=.5)),test_baseline_log_loss=float(log_loss(test[y],np.full(len(test),train[y].mean()))))
            obj["target_min"]=int(train.target.min());obj["target_max"]=int(train.target.max())
        out[name]=obj
    PATH.write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k not in ("hashes","score","chase")},indent=2))
    print("Score test MAE",out["score"]["test_mae"],"baseline",out["score"]["test_baseline_mae"],"Chase test log loss",out["chase"]["test_log_loss"],"baseline",out["chase"]["test_baseline_log_loss"])

def load_extras(matches):
    artifact=json.loads(PATH.read_text())
    if artifact["hashes"]!=source_hashes() or artifact["cutoff"]!=str(TARGET):
        raise ValueError("Supplemental prediction model does not match scorecard data.")
    _,h=construct(matches)
    return artifact,h

def outcome(model,features,logistic=False):
    x=np.array([features[k] for k in model["features"]])
    z=float(np.dot((x-np.array(model["mean"]))/np.array(model["scale"]),model["coef"])+model["intercept"])
    return float(1/(1+np.exp(-np.clip(z,-30,30)))) if logistic else z

def score_prediction(artifact,h,a,b,venue):
    if len(h.bat[a])<5 or len(h.bowl[b])<5: return None
    m=artifact["score"]; p=outcome(m,h.snapshot(a,b,venue,TARGET))
    return round(p),max(0,round(p-m["radius"])),max(0,round(p+m["radius"]))

def chase_prediction(artifact,h,first,chasing,venue,target):
    m=artifact["chase"]
    if not m["target_min"]<=target<=m["target_max"] or len(h.bat[first])<5 or len(h.bowl[chasing])<5: return None
    return outcome(m,h.snapshot(first,chasing,venue,TARGET,target),True)

def order_prediction(artifact,h,first,chasing,venue):
    # Older deployed artifacts contain only score and chase models.
    if "order" not in artifact or len(h.bat[first])<5 or len(h.bowl[chasing])<5:
        return None
    return outcome(artifact["order"],h.snapshot(first,chasing,venue,TARGET),True)

if __name__=="__main__": fit_extras()
