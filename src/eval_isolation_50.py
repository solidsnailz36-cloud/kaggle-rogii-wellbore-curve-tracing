import csv,json,sys,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,"./project/src")
import eval_b12_v2 as e
from scipy import ndimage
RAW=e.RAW; OUT=e.OUT/'isolation_50'; OUT.mkdir(parents=True,exist_ok=True)
with (RAW/'train_curves_b12.csv').open(newline='') as f: rows=list(csv.DictReader(f))
e.ROWS={r['id']:r for r in rows}; ids=sorted(e.ROWS)[:50]

def strict_link(tracks):
    if not tracks:return []
    oriented=[]
    for s in tracks:
        p=s.points if s.points[0,1]<=s.points[-1,1] else s.points[::-1]
        oriented.append(p)
    order=sorted(range(len(tracks)),key=lambda i:int(oriented[i][0,1])); starts=np.array([oriented[i][0,1] for i in order]); cand=[]
    for a,s in enumerate(tracks):
        p=oriented[a]; end=p[-1].astype(float); dt=e.direction(p,False)
        lo=np.searchsorted(starts,end[1],side='left'); hi=np.searchsorted(starts,end[1]+24,side='right')
        for pos in range(lo,hi):
            b=order[pos]
            if a==b:continue
            q=oriented[b]; dy=float(q[0,1]-end[1])
            if dy<0 or dy>24:continue
            db=e.direction(q,True); angle=float(np.degrees(np.arccos(np.clip(np.dot(dt,db),-1,1))))
            if angle>35:continue
            projection=end[0]+dt[0]/max(abs(dt[1]),.2)*dy; dx=abs(float(q[0,0]-projection))
            if dx>12:continue
            cd=float(np.linalg.norm(s.color-tracks[b].color))
            if cd>35:continue
            cand.append((.45*dx/12+.35*angle/35+.2*cd/35,a,b))
    succ={};pred=set()
    for _,a,b in sorted(cand):
        if a not in succ and b not in pred:succ[a]=b;pred.add(b)
    out=[];seen=set()
    for first in [i for i in order if i not in pred]+order:
        if first in seen:continue
        cur=first;line=[]
        while cur not in seen:
            seen.add(cur);part=oriented[cur].tolist()
            if line:
                gap=float(np.linalg.norm(np.subtract(part[0],line[-1])))
                if gap<=6:line.extend(part[1:])
                else:line.extend(part)
            else:line.extend(part)
            if cur not in succ:break
            cur=succ[cur]
        if e.curve_len(line)>=50:out.append((e.curve_len(line),line))
    out.sort(key=lambda x:x[0],reverse=True)
    return [line for _,line in out[:e.MAX_CURVES]]

def write_records(name,records):
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    for r in records:(folder/f"{r['id']}.json").write_text(json.dumps(r,separators=(',',':')))

def score_records(records):
    return e.evaluate(records)

print('ids',len(ids),flush=True)
v1_reports=[]
for thr in (.60,.65,.70):
    records=[];t0=time.time()
    for wid in ids:
        try: curves=e.v1_predict(wid,thr);err=None
        except Exception: curves=[];err=traceback.format_exc()
        records.append({'id':wid,'curves':curves,'error':err,'postprocess_seconds':0.0,'inference_seconds':0.0})
    report=score_records(records);v1_reports.append({'threshold':thr,**{k:v for k,v in report.items() if k!='per_well'}});write_records(f'v1_thr_{thr:.2f}',records)
    print('v1',thr,report['curve_pq'],report['mean_pairs_per_window'],report['mean_missed_per_window'],report['mean_spurious_per_window'],report['matched_pair_mean_f'],'seconds',time.time()-t0,flush=True)
# strict v2 graph edges, no transition
records=[];t0=time.time()
for n,wid in enumerate(ids,1):
    try:
        p,origin=e.load_prob(wid); full=e.load_rgb(wid);x0,y0=origin;rgb=full[y0:y0+p.shape[0],x0:x0+p.shape[1]];z=e.zone_mask(e.ROWS[wid],origin,p.shape)
        mask=e.hysteresis(p,z,.55,.65,.45);sk=e.skeletonize(mask);edges,_=e.graph_edges(sk,p,rgb,origin);tracks=[edge['s'] for edge in edges]; curves=strict_link(tracks);err=None
    except Exception:
        curves=[];err=traceback.format_exc()
    records.append({'id':wid,'curves':curves,'error':err,'postprocess_seconds':0.0,'inference_seconds':0.0})
    if n%10==0:print('strict v2 processed',n,flush=True)
report=score_records(records);write_records('v2_strict',records)
result={'v1':v1_reports,'v2_strict':{k:v for k,v in report.items() if k!='per_well'},'settings':{'low':.55,'high':.65,'component_mean':.45,'dy':[0,24],'angle':35,'dx':12,'color_dist':35,'min_len':50}}
(Path(OUT/'report.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)