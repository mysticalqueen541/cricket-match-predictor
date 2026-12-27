"""Train in-play models from Cricsheet and verified licensed delivery exports.
Usage: python train_live.py /path/to/t20s_male_json.zip [--cricbuzz-export authorized.json]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import argparse,json,hashlib,zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,log_loss,mean_absolute_error
from career_forecasts import source_data,hashes,CareerState,VALID,TEST
from live_forecasts import features,prior,infer,PATH,VERSION
from config import TARGET,PROCESSED
from collect_data import team

def match_priors():
    results,contexts,phases=source_data()
    c=contexts.set_index("match_id"); p=phases.set_index("match_id")
    state=CareerState(); out={}
    for day,g in results.groupby("date",sort=True):
        pending=[]
        for r in g.itertuples(index=False):
            if r.match_id not in c.index: continue
            ctx=c.loc[r.match_id]; bat,bowl=ctx.batting_first,ctx.chasing
            score=int(ctx.target)-1
            if r.source in {"Cricsheet","Cricbuzz licensed export"}:
                out[r.match_id]=(day,bat,bowl,r.venue,r.winner,score,
                    prior(state,bat,bowl,r.venue),prior(state,bowl,bat,r.venue))
            pending.append(("score",bat,bowl,r.venue,score))
            if r.match_id in p.index:
                for m in ("powerplay_runs","powerplay_wickets","innings_sixes"):
                    pending.append((m,bat,bowl,r.venue,int(p.loc[r.match_id,m])))
        for m,bat,bowl,ground,val in pending: state.metrics[m].add(bat,bowl,ground,val)
        state.add_results(g)
    return out

def delivery_inputs(path, cricbuzz_export=None):
    """The same validated delivery inputs used by career/phase rebuilds."""
    imported={}
    if cricbuzz_export is not None:
        from cricbuzz_import import load_verified_export
        imported=load_verified_export(cricbuzz_export,path)
    with zipfile.ZipFile(path) as archive:
        for file in archive.namelist():
            if file.endswith(".json"):
                yield Path(file).stem,json.loads(archive.read(file))
    yield from imported.items()

def verify_training_inputs(path,cricbuzz_export=None):
    """Do not silently train on a different archive or omit a licensed export."""
    meta=json.loads((PROCESSED/"career_evidence.json").read_text())
    def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if meta["cutoff_exclusive"]!=str(TARGET):
        raise ValueError("Career evidence cutoff differs from this training release")
    if meta["archive_sha256"]!=digest(path):
        raise ValueError("Archive differs from the career evidence rebuild")
    expected=meta.get("cricbuzz_export_sha256")
    supplied=digest(cricbuzz_export) if cricbuzz_export is not None else None
    if expected!=supplied:
        raise ValueError("Provide the same authorized Cricbuzz export used in the career evidence rebuild")
    return {"archive_sha256":meta["archive_sha256"],"cricbuzz_export_sha256":supplied}

def rows_from_archive(path,cricbuzz_export=None):
    priors=match_priors()
    rows=defaultdict(list); matches=set(); delivery_count=0; excluded=0
    seen=set()
    for mid,obj in delivery_inputs(path,cricbuzz_export):
        if mid not in priors: continue
        if mid in seen: raise ValueError(f"Duplicate training fixture: {mid}")
        seen.add(mid)
        day,bat,bowl,ground,winner,final,firstprior,secondprior=priors[mid]
        innings=[x for x in obj["innings"] if not x.get("super_over")]
        if any(v.get("penalty_runs") for v in innings):
            excluded+=1; continue
        local=defaultdict(list); deliveries=0
        for ix,inn in enumerate(innings):
            a,b=(bat,bowl) if ix==0 else (bowl,bat)
            assert team(inn["team"])==a
            elo,base=firstprior if ix==0 else secondprior
            target=final+1 if ix else None
            r=w=balls=0
            vals=[(balls,r,w)]
            for ov in inn["overs"]:
                for d in ov["deliveries"]:
                    deliveries+=1
                    r+=d["runs"]["total"]
                    w+=sum(v["kind"] not in ("retired hurt","retired not out") for v in d.get("wickets",[]))
                    extra=d.get("extras",{})
                    balls+=int("wides" not in extra and "noballs" not in extra)
                    vals.append((balls,r,w))
            if ix==0: assert final==r,(mid,final,r)
            if balls>120 or w>10: break
            # All deliveries were read. Use every second legal-ball state plus
            # non-legal delivery changes and closing states to reduce correlation.
            for j,(bl,rr,ww) in enumerate(vals):
                terminal=bl==120 or ww==10 or (ix==1 and rr>=target)
                if ix==1 and terminal: continue
                if j and j!=len(vals)-1 and bl%2 and bl!=vals[j-1][0]: continue
                if j and (bl,rr,ww)==vals[j-1]: continue
                x=features(bl,rr,ww,elo,base,target)
                if ix==0:
                    local["first_win"].append((day,mid,x,int(winner==a),bl))
                    if not terminal:
                        local["remaining_runs"].append((day,mid,x,final-rr,bl))
                else:
                    local["chase_win"].append((day,mid,x,int(winner==a),bl))
        else:
            for k,v in local.items(): rows[k].extend(v)
            deliveries and matches.add(mid)
            delivery_count+=deliveries
            continue
        excluded+=1
    missing=set(priors)-seen
    if missing:
        raise ValueError(f"{len(missing)} eligible fixtures missing from training inputs; rebuild with the complete verified archive/export")
    return rows,matches,delivery_count,excluded

def fit(name,rows):
    days=np.array([x[0].isoformat() for x in rows]); mids=np.array([x[1] for x in rows])
    X=np.stack([x[2] for x in rows]); y=np.array([x[3] for x in rows],float)
    balls=np.array([x[4] for x in rows])
    tr=days<str(VALID); va=(days>=str(VALID))&(days<str(TEST)); te=days>=str(TEST)
    assert not set(mids[tr])&set(mids[te]) and min(tr.sum(),va.sum(),te.sum())>100
    classification=name!="remaining_runs"
    # Use only training data to estimate coefficients. Choose regularisation and
    # temporal weights on 2025 validation, evaluate once on 2026 held-out matches.
    def loss(labels,p): return log_loss(labels,np.clip(p,1e-9,1-1e-9),labels=[0,1]) if classification else mean_absolute_error(labels,np.maximum(0,p))
    candidates=[]
    for half in (None,5):
        weight=np.ones(tr.sum()) if half is None else np.exp2(-(2025-np.array([int(d[:4]) for d in days[tr]]))/half)
        scaler=StandardScaler().fit(X[tr],sample_weight=weight)
        zx=scaler.transform(X[tr])
        for alpha in (1,10,100):
            est=LogisticRegression(C=1/alpha,max_iter=300) if classification else Ridge(alpha=alpha)
            est.fit(zx,y[tr],sample_weight=weight)
            m={"type":"logistic" if classification else "ridge","mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"coef":est.coef_.reshape(-1).tolist(),"intercept":float(np.asarray(est.intercept_).reshape(-1)[0]),"half_life":half,"alpha":alpha}
            candidates.append((loss(y[va],infer(m,X[va])),m))
    val,model=min(candidates,key=lambda t:t[0]); pred=infer(model,X[te]); model.update(validation_loss=float(val),test_loss=float(loss(y[te],pred)),train_states=int(tr.sum()),validation_states=int(va.sum()),test_states=int(te.sum()),train_matches=len(set(mids[tr])),validation_matches=len(set(mids[va])),test_matches=len(set(mids[te])))
    if classification:
        model.update(test_accuracy=float(accuracy_score(y[te],pred>=.5)),test_brier=float(np.mean((pred-y[te])**2)))
    else: model.update(test_mae=float(mean_absolute_error(y[te],np.maximum(0,pred))))
    # Grouped checkpoints communicate how performance changes with match progress.
    model["test_checkpoints"]={}
    for label,mask in [("powerplay",balls[te]<=36),("middle",(balls[te]>36)&(balls[te]<=90)),("death",balls[te]>90)]:
        if np.any(mask): model["test_checkpoints"][label]=float(accuracy_score(y[te][mask],pred[mask]>=.5) if classification else mean_absolute_error(y[te][mask],np.maximum(0,pred[mask])))
    return model

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("archive",type=Path);parser.add_argument("--cricbuzz-export",type=Path);a=parser.parse_args()
    provenance=verify_training_inputs(a.archive,a.cricbuzz_export)
    rows,matches,deliveries,excluded=rows_from_archive(a.archive,a.cricbuzz_export)
    print("Matches",len(matches),"delivery records",deliveries,"states",{k:len(v) for k,v in rows.items()},flush=True)
    models={}
    for name,r in rows.items():
        models[name]=fit(name,r)
        print(name,{k:v for k,v in models[name].items() if k.startswith("test")},flush=True)
    artifact={"version":VERSION,"cutoff_exclusive":str(TARGET),"source":"Cricsheet men's T20I archive"+(" + licensed Cricbuzz export" if a.cricbuzz_export else ""),"source_sha256":provenance["archive_sha256"],"cricbuzz_export_sha256":provenance["cricbuzz_export_sha256"],"source_hashes":hashes(),"matches":len(matches),"delivery_records":deliveries,"excluded_penalty_or_invalid":excluded,"validation_year":2025,"test_year":2026,"models":models}
    PATH.write_text(json.dumps(artifact,indent=2)+"\n")

