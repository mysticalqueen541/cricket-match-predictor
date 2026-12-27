"""Full-career, pre-toss forecasts. Train offline: python career_forecasts.py.
Only dated records strictly before each fixture are used; 2025 selects models
and calibrates residuals, 2026 is held out. Runtime uses JSON + numpy only.
"""
from collections import defaultdict, deque
from datetime import date
import hashlib
import json
import math
import numpy as np
import pandas as pd
from config import ARTIFACTS, PROCESSED, TARGET, TEAM_A, TEAM_B, VENUE
from features import State, SIGNED, elo_probability

FILES = ("career_results.csv.gz", "career_context.csv.gz", "phase_history.csv.gz")
PATH = ARTIFACTS / "career_forecasts.json"
METRICS = ("score", "powerplay_runs", "powerplay_wickets", "innings_sixes")
VALID = date(2025, 1, 1)
TEST = date(2026, 1, 1)
DEFAULTS = dict(score=150., powerplay_runs=43., powerplay_wickets=1.7, innings_sixes=5.)

def hashes():
    return {f: hashlib.sha256((PROCESSED/f).read_bytes()).hexdigest() for f in FILES}

def source_data():
    r,c,p = [pd.read_csv(PROCESSED/f, dtype={"match_id":str}) for f in FILES]
    for frame in (r,c,p):
        frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d").dt.date
        if frame.match_id.duplicated().any() or (frame.date>=TARGET).any():
            raise ValueError("Duplicate or post-cutoff fixture")
    if not ((r.winner==r.team_a)|(r.winner==r.team_b)).all():
        raise ValueError("Invalid winner in career results")
    by=r.set_index("match_id")
    for row in c.itertuples(index=False):
        m=by.loc[row.match_id]
        if (row.date,row.venue,row.winner)!=(m.date,m.venue,m.winner) or {row.batting_first,row.chasing}!={m.team_a,m.team_b}:
            raise ValueError("Context mismatch: "+row.match_id)
    by=c.set_index("match_id")
    for row in p.itertuples(index=False):
        m=by.loc[row.match_id]
        if (row.date,row.venue,row.batting,row.bowling)!=(m.date,m.venue,m.batting_first,m.chasing):
            raise ValueError("Phase mismatch: "+row.match_id)
        if not (0<=row.powerplay_wickets<=10 and 0<=row.powerplay_runs<=m.target-1 and 0<=6*row.innings_sixes<=m.target-1):
            raise ValueError("Impossible phase score: "+row.match_id)
    return r,c,p

class Series:
    def __init__(self):
        self.seq=deque(maxlen=250); self.total=0.; self.n=0
    def add(self,v):
        self.seq.append(float(v)); self.n+=1; self.total+=v
    def mean(self,base,n=None,k=5):
        if n is None: return (self.total+k*base)/(self.n+k)
        s=list(self.seq)[-n:]; return (sum(s)+k*base)/(len(s)+k)

class MetricHistory:
    def __init__(self,metric):
        self.metric=metric; self.bat=defaultdict(Series); self.bowl=defaultdict(Series)
        self.venue=defaultdict(Series); self.pair=defaultdict(Series); self.all=Series()
    def snapshot(self,a,b,ground,elo):
        default=DEFAULTS[self.metric]
        recent=self.all.mean(default,250,k=0) if self.all.n else default
        A,B,V,H=self.bat[a],self.bowl[b],self.venue[ground],self.pair[a,b]
        vals=[recent, self.all.mean(default,None), A.mean(recent,5), A.mean(recent,20), A.mean(recent),
            B.mean(recent,5),B.mean(recent,20),B.mean(recent),V.mean(recent,30),V.mean(recent),
            H.mean(recent,20),H.mean(recent),math.log1p(A.n),math.log1p(B.n),math.log1p(V.n),math.log1p(H.n),elo/400]
        return np.array(vals,dtype=float)
    def add(self,a,b,ground,value):
        for s in (self.bat[a],self.bowl[b],self.venue[ground],self.pair[a,b],self.all): s.add(value)
    def eligible(self,a,b):
        return min(self.bat[a].n,self.bowl[b].n)>=5

class CareerState:
    def __init__(self):
        self.team=State(); self.results=defaultdict(Series); self.h2h=defaultdict(Series)
        self.metrics={m:MetricHistory(m) for m in METRICS}
    def winner_x(self,a,b,ground,day):
        z=self.team.snapshot(a,b,ground,day)
        return np.array([z[k] for k in SIGNED]+[self.results[a].mean(.5)-self.results[b].mean(.5),
            self.h2h[a,b].mean(.5)-self.h2h[b,a].mean(.5)],dtype=float)
    def metric_x(self,m,a,b,ground,conditional=True):
        hist=self.metrics[m]
        x=hist.snapshot(a,b,ground,self.team.elo[a]-self.team.elo[b])
        if conditional: return x
        y=hist.snapshot(b,a,ground,self.team.elo[b]-self.team.elo[a])
        # Symmetric features, independent of actual batting order.
        return np.r_[(x+y)/2,np.abs(x-y)]
    def add_results(self,g):
        for r in g.itertuples(index=False):
            a,b=r.team_a,r.team_b; w=int(r.winner==a)
            self.results[a].add(w);self.results[b].add(1-w)
            self.h2h[a,b].add(w);self.h2h[b,a].add(1-w)
        self.team.update_date(g)

def construct(data=None):
    results,contexts,phases=source_data() if data is None else data
    state=CareerState(); rows=defaultdict(list)
    cm=contexts.set_index("match_id"); pm=phases.set_index("match_id")
    for day,g in results.sort_values(["date","match_id"]).groupby("date",sort=True):
        pending=[]
        for r in g.itertuples(index=False):
            a,b,ground=r.team_a,r.team_b,r.venue
            if min(state.results[a].n,state.results[b].n)>=5:
                rows["winner"].append((day,r.match_id,state.winner_x(a,b,ground,day),int(r.winner==a)))
            if r.match_id not in cm.index: continue
            ctx=cm.loc[r.match_id]; bat,bowl=ctx.batting_first,ctx.chasing
            targets={"score":int(ctx.target)-1}
            if r.match_id in pm.index:
                ph=pm.loc[r.match_id];targets.update({m:int(ph[m]) for m in METRICS if m!="score"})
            for m,val in targets.items():
                h=state.metrics[m]
                if h.eligible(bat,bowl):
                    rows[m+"_order"].append((day,r.match_id,state.metric_x(m,bat,bowl,ground),val))
                    if m=="score":
                        x=state.metric_x(m,bat,bowl,ground)
                        rows["chase"].append((day,r.match_id,np.r_[x,ctx.target,ctx.target-x[3]],int(ctx.winner==bowl)))
                if h.eligible(a,b) and h.eligible(b,a):
                    rows[m].append((day,r.match_id,state.metric_x(m,a,b,ground,False),val))
                pending.append((m,bat,bowl,ground,val))
        # No same-date match can affect this day's features.
        for m,a,b,ground,val in pending: state.metrics[m].add(a,b,ground,val)
        state.add_results(g)
    return rows,state

def predict_one(model,x):
    x=np.asarray(x,float)
    method=model["method"]
    if method=="elo":
        return 1/(1+10**(-x[...,0]/400))
    if method=="constant": return np.full(x.shape[:-1],model["probability"])
    if method=="global":
        p=x[...,0]
    elif method=="recent_pair":
        p=(x[...,3]+x[...,6])/2
    else:
        z=((x-np.array(model["mean"]))/np.array(model["scale"]))@np.array(model["coef"])+model["intercept"]
        if method=="logistic": return 1/(1+np.exp(-np.clip(z,-30,30)))
        p=z
    return np.clip(p,0,10) if model.get("metric")=="powerplay_wickets" else np.maximum(0,p)

def weighted(days,half):
    if half is None: return np.ones(len(days))
    return np.exp2(-np.array([(VALID-d).days for d in days])/365.25/half)

def fit_rows(name,rows):
    from sklearn.linear_model import Ridge,LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error,log_loss,accuracy_score
    days=np.array([r[0] for r in rows]); X=np.stack([r[2] for r in rows]); y=np.array([r[3] for r in rows],float)
    tr=days<VALID;va=(days>=VALID)&(days<TEST);te=days>=TEST
    assert min(tr.sum(),va.sum(),te.sum())>100
    iswin=name=="winner"; is_chase=name=="chase"; classification=iswin or is_chase; metric=name.removesuffix("_order")
    loss=(lambda a,b:log_loss(a,np.clip(b,1e-9,1-1e-9),labels=[0,1])) if classification else mean_absolute_error
    baselines=[dict(method="elo")] if iswin else [dict(method="constant",probability=float(y[tr].mean()))] if is_chase else [dict(method="global",metric=metric),dict(method="recent_pair",metric=metric)]
    candidates=list(baselines)
    for half in (None,3,6):
        w=weighted(days[tr],half);xx=X[tr];yy=y[tr]
        if iswin:
            # Mirroring + zero intercept ensures team-label invariance.
            xx=np.r_[xx,-xx];yy=np.r_[yy,1-yy];w=np.r_[w,w]
        sc=StandardScaler(with_mean=not iswin).fit(xx,sample_weight=w)
        mean=np.zeros(xx.shape[1]) if iswin else sc.mean_
        z=(xx-mean)/sc.scale_
        for alpha in (1,10,100):
            est=LogisticRegression(C=1/alpha,fit_intercept=not iswin,max_iter=1000) if classification else Ridge(alpha=alpha)
            est.fit(z,yy,sample_weight=w)
            candidates.append(dict(method="logistic" if classification else "ridge",metric=metric,half_life_years=half,alpha=alpha,
                mean=mean.tolist(),scale=sc.scale_.tolist(),coef=est.coef_.reshape(-1).tolist(),intercept=float(np.asarray(est.intercept_).reshape(-1)[0])))
    model=min(candidates,key=lambda m:loss(y[va],predict_one(m,X[va])))
    pv=predict_one(model,X[va]);pt=predict_one(model,X[te])
    model.update(train=int(tr.sum()),validation=int(va.sum()),test=int(te.sum()),training_from=str(days[tr].min()),
        validation_loss=float(loss(y[va],pv)),test_loss=float(loss(y[te],pt)),
        test_baseline_loss=float(loss(y[te],predict_one(baselines[0],X[te]))),metric=metric)
    if classification:
        model["test_accuracy"]=float(accuracy_score(y[te],pt>=.5))
        model["test_brier"]=float(np.mean((pt-y[te])**2))
        if is_chase:
            model["target_min"]=int(X[tr,-2].min());model["target_max"]=int(X[tr,-2].max())
            if model["method"]=="logistic" and sum(model["coef"][i]/model["scale"][i] for i in (-1,-2))>0:
                raise ValueError("Chase model violates target monotonicity")
    else:
        residual=y[va]-pv
        radius=float(np.quantile(np.abs(residual),.8,method="higher"))
        # A conservative lower-threshold call; empirical validation residuals
        # are used for the forecast, not the 2026 labels.
        lower=float(np.quantile(residual,.35,method="lower"))
        step=5 if metric in ("score","powerplay_runs") else 1
        thresholds=np.maximum(0,np.floor((pt+lower)/step)*step)
        model.update(radius=radius,threshold_offset=lower,threshold_step=step,
            test_interval_coverage=float(np.mean(np.abs(y[te]-pt)<=radius)),
            test_threshold_hit_rate=float(np.mean(y[te]>=thresholds)))
    return model

def train():
    data=source_data();rows,state=construct(data)
    artifact={"source_hashes":hashes(),"cutoff_exclusive":str(TARGET),"validation_year":2025,"test_year":2026,
        "data_counts":{"results":len(data[0]),"first_innings":len(data[1]),"phases":len(data[2])},
        "models":{name:fit_rows(name,rr) for name,rr in rows.items()}}
    PATH.write_text(json.dumps(artifact,indent=2)+"\n")
    return artifact,state

def load_career_forecasts():
    artifact=json.loads(PATH.read_text())
    if artifact["source_hashes"]!=hashes() or artifact["cutoff_exclusive"]!=str(TARGET):
        raise ValueError("Full-career forecast artifacts do not match their data")
    _,state=construct()
    return artifact,state

def forecast(artifact,state,a,b,ground):
    if a==b: raise ValueError("Choose two different teams")
    models=artifact["models"]
    out={"team_a":a,"team_b":b,"venue":ground,"date":str(TARGET),"probability_a":None,"probability_b":None}
    if min(state.results[a].n,state.results[b].n)>=5:
        p=float(predict_one(models["winner"],state.winner_x(a,b,ground,TARGET)))
        out.update(probability_a=p,probability_b=1-p)
    def one(m,t,o,conditional):
        history=state.metrics[m]
        if not history.eligible(t,o) or (not conditional and not history.eligible(o,t)): return None
        mod=models[m+"_order" if conditional else m]
        p=float(predict_one(mod,state.metric_x(m,t,o,ground,conditional)))
        step=mod["threshold_step"]
        hi=math.ceil(p+mod["radius"])
        if m=="powerplay_wickets": hi=min(10,hi)
        return {"estimate":round(p,3),"low":max(0,math.floor(p-mod["radius"])),"high":hi,
            "threshold":int(max(0,math.floor((p+mod["threshold_offset"])/step)*step))}
    out["pre_toss"]={m:one(m,a,b,False) for m in METRICS}
    out["batting_first"]={t:{m:one(m,t,o,True) for m in METRICS} for t,o in ((a,b),(b,a))}
    # Hypothetical chase probabilities use projected totals, never inputs
    # from the upcoming match itself. If the teams lack innings data, omit.
    out["chase_scenarios"]={}
    for t,o in ((a,b),(b,a)):
        projected=out["batting_first"][t]["score"]
        if projected is None:
            out["chase_scenarios"][o]=None
            continue
        target=round(projected["estimate"])+1
        x=state.metric_x("score",t,o,ground)
        if not models["chase"]["target_min"]<=target<=models["chase"]["target_max"]:
            out["chase_scenarios"][o]=None
            continue
        prob=float(predict_one(models["chase"],np.r_[x,target,target-x[3]]))
        out["chase_scenarios"][o]={"target":target,"probability":prob}
    return out

if __name__=="__main__":
    artifact,state=train()
    result=forecast(artifact,state,TEAM_A,TEAM_B,VENUE)
    (ARTIFACTS/"career_prediction.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    for k,v in artifact["models"].items():
        print(k,v["method"],v["train"],v["validation"],v["test"],round(v["test_loss"],3),round(v["test_baseline_loss"],3),v.get("test_threshold_hit_rate",v.get("test_accuracy")))
