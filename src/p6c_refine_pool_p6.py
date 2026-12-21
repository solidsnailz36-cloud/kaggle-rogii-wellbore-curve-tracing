from train_p6 import *

def load_json(path):
    return json.loads(path.read_text())


def metrics_all(rows):
    return dict(metrics=summary(rows),density={s:summary([r for r in rows if lo<=r['gt_curves']<=hi])
                 for s,(lo,hi) in STRATA.items()},wells=rows)


def output_path(w,config):
    tag, tau, weighted=config
    return ROOT/'pools'/f'{w}_{tag}_{tau}_{int(weighted)}.pkl'


def overlap_features(curves,x):
    # Sweep in decreasing length. Maintain the x positions for each attained row.
    stronger={}
    result=[]
    for i,curve in enumerate(curves):
        if not curve:
            result.append([0]*14)
            continue
        pts=np.concatenate(curve)
        y,ix=np.unique(pts[:,1],return_index=True)
        xval=pts[ix,0]
        distance=np.empty(len(y),'f');close=np.zeros(len(y))
        containment=[{}, {}, {}]
        for j,(row,xx) in enumerate(zip(y,xval)):
            prev=stronger.get(row,())
            ds=[(k,abs(xx-p)) for k,p in prev]
            distance[j]=min((d for _,d in ds),default=99999)
            close[j]=sum(d<=15 for _,d in ds)
            for k,d in ds:
                for radius, counts in zip((4,8,15),containment):
                    if d<=radius:counts[k]=counts.get(k,0)+1
        for row,xx in zip(y,xval):stronger.setdefault(row,[]).append((i,xx))
        dx=np.concatenate([np.diff(a[:,0]) for a in curve]);dy=np.concatenate([np.diff(a[:,1]) for a in curve])
        q=np.quantile(xval,[.25,.75])
        result.append([*[(distance<=k).mean() for k in (4,8,15)],close.mean(),close.max(),
                       q[1]-q[0],np.max(np.abs(xval-np.median(xval))),np.mean(dx==0) if len(dx) else 0,
                       np.mean(np.abs(dx)/np.maximum(1,np.abs(dy))) if len(dx) else 0,
                       np.mean(np.abs(np.diff(dx))) if len(dx)>1 else 0,len(y),
                       *[max(c.values(),default=0)/len(y) for c in containment]])
    context=x[:,[0,4,9,22,27]]
    z=(context-context.mean(0))/context.std(0).clip(.001)
    return np.column_stack([x,np.asarray(result,dtype='f'),z]).astype('f')


def pool(w,config):
    path=output_path(w,config)
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    tag,tau,weighted=config
    params=load_json(ROOT/'track_cal.json')[tag]
    from unittest.mock import patch
    def read(key):
        d=read_graph('track',key)
        d['z']=d['z'][:,:5]
        return d
    with patch.object(track_f,'geometry',geometry),patch.object(track_f,'read',read),          patch.object(track_f,'scores2',lambda key,*_:calibrated('track',key,params,tag)):
        curves,x,zone,st=track_f.candidates2(w,None,0,False,tau,weighted)
    assert st['exact_optimal'] and not st['timeouts'] and not st['fallback'],(w,st)
    x=overlap_features(curves,x) if len(x) else np.zeros((0,56),'f')
    y=track_f.labels(truth(w),curves,zone) if w in FOLDS or w in VALID else None
    entry=(curves,x,zone,st,y)
    with path.with_suffix('.tmp').open('wb') as f:pickle.dump(entry,f,protocol=5)
    path.with_suffix('.tmp').replace(path)
    print('pool',w,config,len(curves),round(st['seconds'],3),flush=True)
    return entry



