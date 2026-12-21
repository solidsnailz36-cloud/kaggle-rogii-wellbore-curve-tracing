"""Build and score the P5b atom and track graphs with held-out well folds."""
from extract_p6 import ROOT,WORK,GRAPH,DATA,atoms,well_sets,save,metric
import json
import os
import multiprocessing as mp
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

F = GRAPH/'p4f_trackgraph'
E = GRAPH/'p4e2_chain'
sys.path[:0] = [str(GRAPH/name) for name in ('p4f_trackgraph','p4e2_chain','p4e_ms','p4d_vis','p4d_vis/deps','p4c_hier','p4b_gnn_v2','p4b_gnn')]
# Historical modules resolve their read-only dependencies from the P4f directory.
previous = Path.cwd()
os.chdir(F)
try:
    import supergraph as sg
    import solve_f
    import track_f
    import vision_f as vision
    from models import Network, losses
    from features_p6 import EdgeFeatures, node_features, targets
    from fusion import calibrate, apply
finally:
    os.chdir(previous)
from graph_solver_v2 import endpoints, norm, topk
from run_p4a import summary, distribution, STRATA
from p4a2_oracle import assign, export, score
import lightgbm as lgb

FOLDS = json.loads((F/'folds.json').read_text())
SETS = well_sets()
ROWS = {r['id']:(r,part) for entries in SETS.values() for r,part in entries}
TRAIN = sorted(FOLDS)
VALID = [r['id'] for r,_ in SETS['OOF26']]
ALL = [r['id'] for entries in SETS.values() for r,_ in entries]
TAUS = (-3,-4,-5,-6,-7,-8)


def atomic_npz(path, **data):
    temp=path.with_suffix('.partial.npz')
    np.savez_compressed(temp,**data)
    temp.replace(path)


def truth(w):
    return metric._parse_curves(ROWS[w][0]['curves'],ValueError,'solution')


def pack(w):
    return atoms.load(ROOT/'packs'/f'{w}.npz')


def image(w):
    img=sg.cv2.imread(str(DATA/f'train_images_{ROWS[w][1]}'/f'{w}.tif'))
    assert img is not None,w
    return img[:,:,::-1]


def axis_tangent(t, axis):
    angle=.5*np.arctan2(axis[:,1],axis[:,0])
    ot=np.column_stack([np.cos(angle),np.sin(angle)])
    sign=np.where((ot*t).sum(1)>=0,1,-1)
    v=t+.65*ot*sign[:,None]*norm(axis)[:,None]
    return v/norm(v).clip(.001)[:,None]


def candidates(tips,t,level):
    size=len(tips)
    keys=[]
    for scale in (1,.35,2.5):
        vals=tips*[scale,1]
        tree=sg.cKDTree(vals)
        for delta,k in ((0,32),(130,12),(400,12),(800,10)):
            idx=tree.query(vals+delta*t*[scale,1],k=min(size,k))[1].reshape(size,-1)
            u=np.arange(size,dtype=np.int64)[:,None]
            keys.append((np.minimum(u,idx)*size+np.maximum(u,idx)).ravel())
    a,b=divmod(np.unique(np.concatenate(keys)),size)
    delta=tips[b]-tips[a]
    dist=norm(delta)
    angle=((t[a]-t[b])*delta).sum(1)/dist.clip(1)
    cost=dist*(1.5-angle/3)
    e=np.column_stack([a,b]).astype(np.int32)
    buckets=((-1,30,12),(30,120,7),(120,400,4),(400,800,3)) if level=='atom' else ((-1,120,18),(120,450,11),(450,1200,8))
    keep=[]
    for lo,hi,k in buckets:
        ids=np.flatnonzero((a//2!=b//2)&(dist>lo)&(dist<=hi))
        if len(ids):
            picked=topk(e[ids].ravel(),cost[ids].repeat(2),k)//2
            keep.append(ids[np.unique(picked)])
    ids=np.concatenate(keep) if keep else np.zeros(0,int)
    return e[ids], (1/(1+cost[ids])).astype('f'), np.exp(-dist[ids]/60).astype('f')


def port_features(p,chains):
    free=np.array([[c[0],c[-1]^1] for c in chains]).ravel()
    axis=p['axis'][:,::2].reshape(-1,2).astype('f')[free]
    emb=p['embedding'][:,::2].reshape(-1,p['embedding'].shape[-1]).astype('f')[free]
    win=p['window'][:,::2].ravel()[free]
    return axis,emb,win


def orientation_edges(axis,emb,win,e,tips):
    a,b=e.T
    vec=(tips[b]-tips[a]).astype('f')
    dx,dy=vec.T
    tangent=np.column_stack([dx*dx-dy*dy,2*dx*dy])/np.maximum((vec*vec).sum(1),1)[:,None]
    l,r=axis[a],axis[b]
    left,right=emb[a],emb[b]
    local=win[a]==win[b]
    dot=(left*right).sum(1)/np.maximum(norm(left)*norm(right),.001)
    return np.column_stack([(l*r).sum(1),np.sort(np.column_stack([(l*tangent).sum(1),(r*tangent).sum(1)]),axis=1),
                            local,local*norm(left-right),local*dot,norm(left-right),dot]).astype('f')


def read_graph(level,w):
    with np.load(ROOT/level/'graphs'/f'{w}.npz') as f:
        return dict(f)


def graph_path(level,w):
    return ROOT/level/'graphs'/f'{w}.npz'


def grouped_oracle(d,gt,w):
    att=assign(d,gt)
    pred,_=export(d,att['groups'],att,mode='Full')
    return score(w,gt,pred,d['zone'])['curve_pq']


def labels_of(w,d,e):
    if w not in TRAIN and w not in VALID:
        return {}
    gt=truth(w)
    yn,ye,yb=targets(d,e,gt)
    groups=assign(d,gt)['groups']
    return dict(yn=yn,ye=ye,yb=yb,total=sum(max(0,len(c)-1) for c in groups))


def make_atom(w):
    path=graph_path('atom',w)
    if path.exists():return
    p=pack(w)
    a=p['axis'][:,::2].reshape(-1,2).astype('f')
    t=axis_tangent(p['tangent'].reshape(-1,2).astype('f'),a)
    tips=endpoints(p)
    e,_,_=candidates(tips,t,'atom')
    feat=EdgeFeatures(p)
    x=np.column_stack([node_features(p),p['axis'].reshape(len(p['length']),-1),p['embedding'][:,1]])
    z=np.empty((len(e),0),'f')
    for start in range(0,len(e),50000):
        stop=min(start+50000,len(e))
        edges=e[start:stop]
        block=np.column_stack([feat(edges),orientation_edges(a,feat.emb,feat.windows,edges,tips)])
        if not z.shape[1]:z=np.empty((len(e),block.shape[1]),np.float16)
        if not np.isfinite(block).all():
            raise FloatingPointError(w)
        z[start:stop]=np.clip(block,-65504,65504)
    atomic_npz(path,x=x.astype(np.float16),z=z,e=e,**labels_of(w,p,e))
    print('atom graph',w,len(x),len(e),flush=True)


def fit_trees(level):
    base=ROOT/level
    for fold in (0,1):
        for key in 'neb':
            file=base/f'gb{fold}{key}.txt'
            if file.exists():continue
            xs,ys=[],[]
            for w in TRAIN:
                if FOLDS[w]==fold:continue
                with np.load(graph_path(level,w)) as f:
                    y=f['y'+key]
                    rng=np.random.default_rng(int(w,16))
                    pos=np.flatnonzero(f['ye'] if key=='b' else y)
                    neg=np.flatnonzero(~y) if key!='b' else np.zeros(0,int)
                    positive=min(len(pos),3500 if key!='b' else 5500)
                    negative=min(len(neg),max(1000,positive*5) if key=='e' else 3500)
                    ids=np.r_[rng.choice(pos,positive,replace=False),rng.choice(neg,negative,replace=False)]
                    if len(ids):
                        xs.append(f['x' if key=='n' else 'z'][ids].astype('f'))
                        ys.append(y[ids])
            x,y=np.concatenate(xs),np.concatenate(ys)
            model=lgb.train(dict(objective='binary',num_leaves=39,max_bin=63,verbosity=-1,force_col_wise=True,
                                 learning_rate=.08,num_threads=6,seed=17),lgb.Dataset(x,label=y),num_boost_round=135)
            model.save_model(str(file.with_suffix('.tmp')))
            file.with_suffix('.tmp').replace(file)
            print('tree',level,fold,key,len(y),flush=True)


def tree_models(level):
    return [[lgb.Booster(model_file=str(ROOT/level/f'gb{k}{key}.txt')) for key in 'neb'] for k in (0,1)]


def tree_predict(w,d,models):
    use=[FOLDS[w]] if w in FOLDS else [0,1]
    outputs=[]
    for i,key in enumerate(('x','z','z')):
        values=d[key]
        outputs.append(np.mean([models[k][i].predict(values.astype('f'),raw_score=True,num_threads=1)
                                for k in use],axis=0).astype('f') if len(values) else np.zeros(0,'f'))
    return outputs


def scores_path(level,w):
    return ROOT/level/'scores'/f'{w}.npz'


_tree_atom=None


def atom_predict(w):
    global _tree_atom
    result=scores_path('atom',w)
    if result.exists():return
    if _tree_atom is None:_tree_atom=tree_models('atom')
    d=read_graph('atom',w)
    values=tree_predict(w,d,_tree_atom)
    atomic_npz(result,**dict(zip('neb',values)))


def read_scores(level,w):
    with np.load(scores_path(level,w)) as f:return dict(f)


def fit_calibration(level, sources, wells):
    result={}
    for key in 'neb':
        X,Y=[],[]
        for w in wells:
            with np.load(graph_path(level,w)) as d:
                y=d['y'+key]
                ix=np.flatnonzero(d['ye']) if key=='b' else np.arange(len(y))
                rng=np.random.default_rng(int(w,16)+51)
                if len(ix)>24000:ix=rng.choice(ix,24000,replace=False)
                X.append(score_matrix(read_scores(level,w),key,sources)[ix])
                Y.append(y[ix])
        result[key]=calibrate(np.vstack(X),np.concatenate(Y))
    return result


def score_matrix(data,key,sources):
    columns=[data[key]]
    if 'mpn' in sources:columns.append(data['m'+key])
    if 'cnn' in sources and key!='n':columns.extend([data['c'+key],data['vis']])
    return np.column_stack(columns)


def calibration(level, sources):
    # Within one outer fold, all raw scores were produced by the same held-out model.
    # Split those scores again so calibration never uses a target well's own labels.
    assert len(TRAIN)==154 and set(FOLDS.values())=={0,1}
    assert set(TRAIN)=={row['id'] for row,_ in SETS['OOF154']}
    route, fits = {}, {}
    for outer in (0, 1):
        group = [w for w in TRAIN if FOLDS[w] == outer]
        for inner in (0, 1):
            targets = group[inner::2]
            fit = group[1-inner::2]
            assert targets and fit and set(fit).isdisjoint(targets)
            key = f'{outer}_{inner}'
            fits[key] = dict(wells=fit, params=fit_calibration(level, sources, fit))
            route.update(dict.fromkeys(targets,key))
    assert set(route)==set(TRAIN)
    return dict(route=route, fits=fits, external=fit_calibration(level,sources,TRAIN))


def calibrated(level,w,params,sources):
    if w in FOLDS:
        fitted = params['fits'][params['route'][w]]
        assert w not in fitted['wells'] and all(FOLDS[u]==FOLDS[w] for u in fitted['wells'])
        params = fitted['params']
    else:
        params = params['external']
    data=read_scores(level,w)
    return [apply(score_matrix(data,k,sources),params[k]) for k in 'neb']


def condensed(w,tau):
    path=ROOT/'condensed'/f'{w}_{tau}.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    p=pack(w)
    with np.load(graph_path('atom',w)) as g:e=g['e']
    cal=json.loads((ROOT/'atom_cal.json').read_text())
    n,s,b=calibrated('atom',w,cal,'gb')
    short=norm(endpoints(p)[e[:,0]]-endpoints(p)[e[:,1]])<=120
    d=dict(e=e[short])
    chains,prob,st=solve_f.solve_graph(p,d,[n,s[short],b[short]],threshold=tau,parallel=False)
    assert st['exact_optimal'] and not st['timeouts'],(w,st)
    chains=[np.asarray(c) for c in chains if p['length'][np.array(c)//2].sum()>=15]
    if not chains:raise RuntimeError(('no condensed tracks',w,tau))
    entry=(chains,prob,st)
    with path.with_suffix('.tmp').open('wb') as f:pickle.dump(entry,f,protocol=5)
    path.with_suffix('.tmp').replace(path)
    return entry


def audit_condensed(w):
    p=pack(w)
    out={}
    for tau in (0,-1,-2):
        chains,_,stats=condensed(w,tau)
        d=sg.macro(p,chains)
        out[str(tau)]=dict(pq=grouped_oracle(d,truth(w),w),nodes=len(chains),stats=stats)
    print('condense trial',w,{k:round(v['pq'],4) for k,v in out.items()},flush=True)
    return out


def geometry(w):
    p=pack(w)
    tau=json.loads((ROOT/'condense_lock.json').read_text())['tau']
    chains,prob,st=condensed(w,tau)
    with np.load(scores_path('atom',w)) as f:n=expit(f['n'])
    d=sg.macro(p,chains)
    d.update(chains=chains,prob=prob,counts=np.array(list(map(len,chains))))
    return p,d,(n,None,None,None)


def make_track(w):
    path=graph_path('track',w)
    if path.exists():return
    p,d,_=geometry(w)
    axis,emb,win=port_features(p,d['chains'])
    def rebuild(tips,t,*args):return candidates(tips,axis_tangent(t,axis),'track')
    from unittest.mock import patch
    with patch.object(sg,'geometry',lambda _:current),patch.object(sg,'image',image),patch.object(sg,'rebuild',rebuild):
        current=(p,d,geometry_n(w))
        x,z,e,_=sg.build(w)
    x=np.column_stack([x,axis.reshape(len(x),4),norm(emb).reshape(len(x),2)])
    z=np.column_stack([z,orientation_edges(axis,emb,win,e,endpoints(d))])
    if not np.isfinite(z).all():
        raise FloatingPointError(w)
    atomic_npz(path,x=x.astype('f'),z=z.astype(np.float32),e=e.astype('i'),**labels_of(w,d,e))
    print('track graph',w,len(x),len(e),flush=True)


def geometry_n(w):
    with np.load(scores_path('atom',w)) as f:return expit(f['n']),None,None,None


def run_parallel(fn,ids,level=None):
    normal,large=[],[]
    for w in ids:
        if level is None:
            with np.load(ROOT/'packs'/f'{w}.npz') as f:n=len(f['length'])
            # Atom packs are larger by design. Separate the rare extreme wells.
            limit=25000
        else:
            with np.load(graph_path(level,w)) as f:n=len(f['x'])
            limit=4000 if level=='track' else 25000
        (large if n>limit else normal).append(w)
    results={}
    for workers,items in ((6,normal),(3,large)):
        if items:
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
                results.update(zip(items,pool.map(fn,items)))
    return [results[w] for w in ids]




