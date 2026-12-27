"""In-play T20I forecasts. Runtime requires only NumPy and the trained JSON."""
from __future__ import annotations
import json
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
from config import ARTIFACTS,TARGET

PATH=ARTIFACTS/"live_forecasts.json"
VERSION=1

def prior(state, batting, bowling, ground):
    """All inputs come from the state BEFORE the fixture, never its result."""
    x=state.metric_x("score",batting,bowling,ground)
    return float(x[-1]), float(np.mean([x[3],x[6],x[8]]))

def features(balls,runs,wickets,elo,baseline,target=None):
    # Fixed feature map shared by training and runtime. Balls are legal balls.
    t=balls/120.; rem=1.-t; w=wickets/10.; r=runs/200.; base=baseline/200.
    rate=(runs+12*baseline/120)/(balls+12)*120/200
    res=rem*(1-.65*w)
    projected=r+rate*res
    v=[t,rem*rem,w,w*w,r,rate,projected,base,elo,
       w*rem,r*w,rate*rem,base*rem,base*res,elo*rem,elo*t,
       t*w*w,r*t,rate*w,rem*rem*base]
    if target is not None:
        need=max(0.,target-runs); n=need/200.
        req=min(36.,need*6/max(1,120-balls))/12.
        smooth=need*120/(max(0,120-balls)+12)/200.
        v.extend([target/200.,n,req,smooth,n*n,req*req,req*w,req*t,
                  n-res*base,n-res*rate,elo*req,base*req,w*n,
                  (rate-req*12/10)*rem,need/max(1,10-wickets)/40])
    return np.asarray(v,dtype=np.float64)

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-30,30)))

def infer(model,x):
    z=((np.asarray(x)-np.array(model["mean"]))/np.array(model["scale"]))@np.array(model["coef"])+model["intercept"]
    return sigmoid(z) if model["type"]=="logistic" else z

@lru_cache(maxsize=1)
def load_live():
    artifact=json.loads(PATH.read_text())
    if artifact["version"]!=VERSION or artifact["cutoff_exclusive"]!=str(TARGET):
        raise ValueError("Live forecast artifact does not match this release.")
    if "source_hashes" in artifact:
        from career_forecasts import hashes
        if artifact["source_hashes"]!=hashes():
            raise ValueError("Live forecasts must be rebuilt with the current career data.")
    return artifact

def live_forecast(artifact,state,batting,bowling,ground,innings,runs,wickets,balls,target=None):
    if batting==bowling: raise ValueError("Select two different teams.")
    if innings not in (1,2) or any(type(v) is not int for v in (runs,wickets,balls)):
        raise ValueError("Enter valid innings, runs, wickets and legal balls.")
    if not (0<=wickets<=10 and 0<=balls<=120 and 0<=runs<=500):
        raise ValueError("Invalid T20I score.")
    if innings==2 and (type(target) is not int or not 1<=target<=501):
        raise ValueError("Enter the first-innings total plus one.")
    if min(state.results[batting].n,state.results[bowling].n)<5:
        raise ValueError("Insufficient team history for a reliable prediction.")
    elo,baseline=prior(state,batting,bowling,ground)
    end=balls==120 or wickets==10
    if innings==2:
        if runs>=target:
            return {"probability_batting":1.,"state":"chase_complete","projected":None}
        if end:
            if runs==target-1: return {"probability_batting":None,"state":"tie","projected":None}
            return {"probability_batting":0.,"state":"chase_complete","projected":None}
    x=features(balls,runs,wickets,elo,baseline,target if innings==2 else None)
    key="first_win" if innings==1 else "chase_win"
    probability=float(infer(artifact["models"][key],x))
    # No terminal winner probability is claimed before the chase has occurred.
    if innings==1:
        projected=runs if end else max(runs,round(runs+max(0,float(infer(artifact["models"]["remaining_runs"],x)))))
        return {"probability_batting":probability,"state":"innings_break" if end else "first_innings","projected":projected}
    return {"probability_batting":probability,"state":"chasing","projected":None}

