#!/usr/bin/env python3
"""B12 ablation and v2 curve post-processing evaluation for exp002."""
from __future__ import annotations
import argparse, csv, itertools, json, os, random, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('HF_HOME','./workspace/work/hf_cache')
os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy import ndimage
from segmentation_models_pytorch import Unet
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize
SEED=42
RAW=Path('./workspace/data')
EXP=Path('./workspace/work/exp002_multibatch')
OUT=EXP/'eval_b12_v2'
CKPT=EXP/'best.pt'
TILE=768; STRIDE=576; BATCH=8; MAX_CURVES=300; CHUNK=8192
V1_THRESHOLDS=(.35,.45,.55)
V2_HIGH_THRESHOLDS=(.55,.65,.75)
V2_COMPONENT_MEANS=(.45,.55)
Image.MAX_IMAGE_PIXELS=None
csv.field_size_limit(sys.maxsize)
class Segment:
    def __init__(self,points,color,confidence):
        self.points=np.asarray(points,dtype=np.int32); self.color=np.asarray(color,dtype=np.float32)
        self.length=float(np.linalg.norm(np.diff(self.points,axis=0),axis=1).sum()) if len(self.points)>1 else 0.
        self.confidence=float(confidence)
def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n'); tmp.replace(path)
def roi(row,size):
    w,h=size; z=json.loads(row['zone']); x0=max(0,int(min(r[0] for r in z))); y0=max(0,int(min(r[1] for r in z)))
    x1=min(w,int(max(r[2] for r in z))+1); y1=min(h,int(max(r[3] for r in z))+1)
    if x1<=x0 or y1<=y0: raise ValueError('empty zone')
    return x0,y0,x1,y1
def starts(length):
    if length<=TILE:return [0]
    out=list(range(0,length-TILE+1,STRIDE))
    if out[-1]!=length-TILE:out.append(length-TILE)
    return out
@torch.inference_mode()
def infer(model,wid,row,device):
    with Image.open(RAW/'train_images_b12'/f'{wid}.tif') as im:
        im.load(); x0,y0,x1,y1=roi(row,im.size); rgb=np.asarray(im.crop((x0,y0,x1,y1)).convert('RGB'))
    h,w=rgb.shape[:2]; coords=[(y,x) for y in starts(h) for x in starts(w)]
    taper=np.maximum(np.hanning(TILE).astype(np.float32),.05); weight=taper[:,None]*taper[None,:]
    total=np.zeros((h,w),np.float32); denom=np.zeros_like(total)
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]; std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    model.eval()
    for offset in range(0,len(coords),BATCH):
        batch=coords[offset:offset+BATCH]; tiles=np.full((len(batch),TILE,TILE,3),255,np.uint8)
        for i,(y,x) in enumerate(batch):
            th=min(TILE,h-y); tw=min(TILE,w-x); tiles[i,:th,:tw]=rgb[y:y+th,x:x+tw]
        tensor=torch.from_numpy(tiles.transpose(0,3,1,2).copy()).to(device=device,memory_format=torch.channels_last).float().div_(255)
        tensor.sub_(mean).div_(std)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16): logits=model(tensor)
        probs=logits.float().sigmoid()[:,0].cpu().numpy()
        for i,(y,x) in enumerate(batch):
            th=min(TILE,h-y); tw=min(TILE,w-x); total[y:y+th,x:x+tw]+=probs[i,:th,:tw]*weight[:th,:tw]; denom[y:y+th,x:x+tw]+=weight[:th,:tw]
    return total/np.maximum(denom,1e-8),(x0,y0)

def cache_prob(wid,p,origin):
    folder=OUT/'probability_cache'; folder.mkdir(parents=True,exist_ok=True); path=folder/f'{wid}.npy'; tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,p)
    tmp.replace(path); atomic_json(path.with_suffix('.json'),{'origin':origin,'shape':p.shape,'tile':TILE,'stride':STRIDE})
def load_prob(wid):
    path=OUT/'probability_cache'/f'{wid}.npy'; meta=json.loads(path.with_suffix('.json').read_text())
    return np.load(path,mmap_mode='r'),tuple(meta['origin'])
def load_rgb(wid):
    with Image.open(RAW/'train_images_b12'/f'{wid}.tif') as im:return np.asarray(im.convert('RGB'))
def zone_mask(row,origin,shape):
    x0,y0=origin; h,w=shape; out=np.zeros((h,w),bool)
    for a,b,c,d in json.loads(row['zone']):
        l=max(x0,int(np.ceil(a))); r=min(x0+w,int(np.floor(c))+1); t=max(y0,int(np.ceil(b))); bot=min(y0+h,int(np.floor(d))+1)
        if r>l and bot>t:out[t-y0:bot-y0,l-x0:r-x0]=True
    return out
def order_component(coords):
    remaining={(int(y),int(x)) for y,x in coords}
    if not remaining:return np.zeros((0,2),np.int32)
    def adjacent(point):
        y,x=point;return [(y+dy,x+dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy or dx) and (y+dy,x+dx) in remaining]
    ends=[point for point in remaining if len(adjacent(point))<=1];current=min(ends) if ends else min(remaining);ordered=[];previous=None
    while current in remaining:
        ordered.append(current);remaining.remove(current)
        choices=[point for point in adjacent(current) if point!=previous]
        if not choices:
            if not remaining:break
            current=min(remaining);previous=None;continue
        if len(choices)>1 and previous is not None:
            incoming=np.asarray(current)-np.asarray(previous);choices.sort(key=lambda point:-float(np.dot(incoming,np.asarray(point)-np.asarray(current))))
        previous,current=current,choices[0]
    return np.asarray(ordered,np.int32)

def curve_len(curve):
    total=0.; prev=None
    for p in curve:
        if p is not None and prev is not None:total+=float(np.hypot(p[0]-prev[0],p[1]-prev[1]))
        prev=p
    return total
def v1_segments(prob,zone,rgb,threshold,x0,y0):
    sk=skeletonize((prob>=threshold)&zone); deg=ndimage.convolve(sk.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant')-sk; sk &= deg<3
    labels,n=ndimage.label(sk,structure=np.ones((3,3),np.uint8)); segs=[]
    for i,sl in enumerate(ndimage.find_objects(labels,max_label=n),1):
        if sl is None:continue
        co=np.argwhere(labels[sl]==i)
        if len(co)<2:continue
        co[:,0]+=sl[0].start; co[:,1]+=sl[1].start; path=order_component(co)
        if len(path)<2:continue
        sample=path[::max(1,len(path)//64)]; col=np.median(rgb[sample[:,0],sample[:,1]],axis=0)
        p=np.rint(approximate_polygon(path[:,::-1],tolerance=1.5)).astype(np.int32)
        if len(p)<2:continue
        p[:,0]+=x0;p[:,1]+=y0
        if tuple(p[0,::-1])>tuple(p[-1,::-1]):p=p[::-1].copy()
        seg=Segment(p,col,float(np.mean(prob[path[:,0],path[:,1]])))
        if seg.length:segs.append(seg)
    return segs
def link_v1(segs):
    if not segs:return []
    order=sorted(range(len(segs)),key=lambda i:int(segs[i].points[0,1])); ys=np.array([segs[i].points[0,1] for i in order]); xs=np.array([segs[i].points[0,0] for i in order]); cand=[]
    for source,s in enumerate(segs):
        x,y=s.points[-1]; lo,hi=np.searchsorted(ys,[y,y+40],side='right')
        for pos in np.flatnonzero(np.abs(xs[lo:hi]-x)<=20)+lo:
            target=order[pos]
            if target==source:continue
            t=segs[target]; cd=float(np.linalg.norm(s.color-t.color))
            if cd<=45:
                dx,dy=t.points[0]-s.points[-1]; cand.append((float(dy/40+abs(dx)/20+cd/45),source,target))
    succ={}; pred=set()
    for _,a,b in sorted(cand):
        if a not in succ and b not in pred:succ[a]=b;pred.add(b)
    out=[]; seen=set()
    for first in order:
        if first in pred or first in seen:continue
        cur=first; line=[]
        while cur not in seen:
            seen.add(cur); ps=segs[cur].points.tolist()
            if line and np.linalg.norm(np.subtract(ps[0],line[-1]))>8:line.append(None)
            line.extend(ps)
            if cur not in succ:break
            cur=succ[cur]
        if curve_len(line)>=50:out.append((curve_len(line),line))
    out.sort(key=lambda x:x[0],reverse=True);return [line for _,line in out[:MAX_CURVES]]
def v1_predict(wid,threshold):
    p,origin=load_prob(wid); row=ROWS[wid]; full=load_rgb(wid); x0,y0=origin; rgb=full[y0:y0+p.shape[0],x0:x0+p.shape[1]]; z=zone_mask(row,origin,p.shape)
    # Original v1 deletes high-degree pixels and uses searchsorted(y, y+40), preserving the baseline defect.
    seg=v1_segments(p,z,rgb,threshold,*origin); return link_v1(seg)
def hysteresis(p,z,low,high,mean_min):
    labels,n=ndimage.label((p>=low)&z,structure=np.ones((3,3),np.uint8))
    if not n:return labels.astype(bool)
    sizes=np.bincount(labels.ravel(),minlength=n+1); sums=np.bincount(labels.ravel(),weights=p.ravel(),minlength=n+1); seeds=np.unique(labels[(p>=high)&z]); seeds=seeds[seeds>0]
    keep=np.zeros(n+1,bool)
    if len(seeds):keep[seeds]=(sums[seeds]/np.maximum(sizes[seeds],1))>=mean_min
    return keep[labels]
def neighbors(sk,y,x):
    h,w=sk.shape;out=[]
    for yy in range(max(0,y-1),min(h,y+2)):
        for xx in range(max(0,x-1),min(w,x+2)):
            if (yy!=y or xx!=x) and sk[yy,xx]:out.append((yy,xx))
    return out
def skeleton_degree(sk):
    h,w=sk.shape;degree=np.zeros((h,w),np.uint8)
    for dy,dx in ((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)):
        source_y=slice(max(0,-dy),min(h,h-dy));source_x=slice(max(0,-dx),min(w,w-dx))
        target_y=slice(max(0,dy),min(h,h+dy));target_x=slice(max(0,dx),min(w,w+dx))
        connected=sk[target_y,target_x]
        if dy and dx:
            connected=connected & ~(sk[target_y,source_x]|sk[source_y,target_x])
        degree[source_y,source_x]+=connected
    return degree*sk

def graph_edges(sk,p,rgb,origin):
    h,w=sk.shape;x0,y0=origin
    degree=skeleton_degree(sk)
    node_pixels=sk&(degree!=2)
    node_labels,node_count=ndimage.label(node_pixels,structure=np.ones((3,3),np.uint8))
    graph_nodes=[];owner=np.full(h*w,-1,np.int32)
    for nid,box in enumerate(ndimage.find_objects(node_labels,max_label=node_count),1):
        if box is None:continue
        yy,xx=np.nonzero(node_labels[box]==nid);yy+=box[0].start;xx+=box[1].start;flats=yy*w+xx
        owner[flats]=len(graph_nodes);graph_nodes.append(flats)
    fragments=sk&~node_pixels
    labels,count=ndimage.label(fragments,structure=np.ones((3,3),np.uint8))
    edges=[]
    offsets=((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))
    for label,sl in enumerate(ndimage.find_objects(labels,max_label=count),1):
        if sl is None:continue
        local=labels[sl]==label;yy,xx=np.nonzero(local);yy+=sl[0].start;xx+=sl[1].start
        if len(yy)<2:continue
        component=np.zeros((sl[0].stop-sl[0].start,sl[1].stop-sl[1].start),bool);component[yy-sl[0].start,xx-sl[1].start]=True
        ordered=order_component(np.column_stack((yy,xx)))
        if len(ordered)<2:continue
        flat=ordered[:,0]*w+ordered[:,1]
        def endpoint_node(point):
            y,x=map(int,point)
            yy,xx=np.mgrid[max(0,y-1):min(h,y+2),max(0,x-1):min(w,x+2)]
            candidates=owner[yy*w+xx]
            cy,cx=np.nonzero(candidates>=0)
            if len(cy):
                node_ids=candidates[cy,cx]
                distance=(yy[cy,cx]-y)**2+(xx[cy,cx]-x)**2
                return int(node_ids[np.lexsort((node_ids,distance))[0]])
            node_id=len(graph_nodes)
            graph_nodes.append(np.asarray([y*w+x],dtype=np.int64))
            owner[y*w+x]=node_id
            return node_id
        start_node=endpoint_node(ordered[0])
        end_node=endpoint_node(ordered[-1])
        sampled=ordered[::max(1,len(ordered)//64)]
        color=np.median(rgb[sampled[:,0],sampled[:,1]],axis=0)
        xy=approximate_polygon(ordered[:,::-1],tolerance=1.0)
        if not np.isfinite(xy).all():xy=ordered[:,::-1]
        xy=np.rint(xy).astype(np.int32);xy[:,0]+=x0;xy[:,1]+=y0
        seg=Segment(xy,color,float(np.mean(p[ordered[:,0],ordered[:,1]])))
        if seg.length>=1:edges.append({'a':start_node,'b':end_node,'s':seg})
    return edges,graph_nodes

def direction(points,at_start):
    n=min(8,len(points)-1)
    if n<=0:return np.array([0.,1.])
    d=points[n]-points[0] if at_start else points[-1]-points[-n-1]; norm=np.linalg.norm(d)
    return d/norm if norm else np.array([0.,1.])
def v2_tracks(wid,low,high,mean_min):
    p,origin=load_prob(wid);row=ROWS[wid];full=load_rgb(wid);x0,y0=origin;rgb=full[y0:y0+p.shape[0],x0:x0+p.shape[1]];z=zone_mask(row,origin,p.shape)
    mask=hysteresis(p,z,low,high,mean_min);sk=skeletonize(mask);edges,_=graph_edges(sk,p,rgb,origin)
    if not edges:return []
    incident={}
    for i,e in enumerate(edges):incident.setdefault(e['a'],[]).append(i);incident.setdefault(e['b'],[]).append(i)
    transition={}
    for node,ids in incident.items():
        cand=[]
        for a,b in itertools.combinations(ids,2):
            ea,eb=edges[a],edges[b];sa,sb=ea['s'],eb['s']
            da=direction(sa.points,True) if ea['a']==node else -direction(sa.points,False);db=direction(sb.points,True) if eb['a']==node else -direction(sb.points,False);cos=float(np.clip(np.dot(da,db),-1,1));cd=float(np.linalg.norm(sa.color-sb.color))
            if cos>.25 and cd>24:continue
            cand.append(((cos+1)*.5+min(cd/100,1)*.22,a,b))
        used=set()
        for _,a,b in sorted(cand):
            if a in used or b in used:continue
            transition[(node,a)]=b;transition[(node,b)]=a;used|={a,b}
    tracks=[];seen=set();starts=[(node,i) for i,e in enumerate(edges) for node in (e['a'],e['b']) if (node,i) not in transition]
    starts += [(e['a'],i) for i,e in enumerate(edges)]
    for node,first in starts:
        if first in seen:continue
        line=[];cur_node=node;edge_i=first;conf_sum=weight_sum=0.;color_sum=np.zeros(3,np.float64)
        while edge_i not in seen:
            seen.add(edge_i);e=edges[edge_i];s=e['s'];forward=e['a']==cur_node;pts=s.points if forward else s.points[::-1];part=pts.tolist()
            if line and part:
                if np.linalg.norm(np.subtract(line[-1],part[0]))>1:line.append(None)
                line.extend(part if line[-1] is None else part[1:])
            else:line.extend(part)
            conf_sum+=s.confidence*max(s.length,1);color_sum+=s.color*max(s.length,1);weight_sum+=max(s.length,1)
            next_node=e['b'] if forward else e['a'];next_edge=transition.get((next_node,edge_i))
            if next_edge is None or next_edge in seen:break
            cur_node,edge_i=next_node,next_edge
        if weight_sum:tracks.append(Segment([q for q in line if q is not None],color_sum/weight_sum,conf_sum/weight_sum))
    return tracks
def link_v2(tracks,min_len,min_conf,max_gap):
    segs=[s for s in tracks if s.length>0]
    if not segs:return []
    oriented=[]
    for s in segs:
        p=s.points if s.points[0,1]<=s.points[-1,1] else s.points[::-1];oriented.append(p)
    order=sorted(range(len(segs)),key=lambda i:int(oriented[i][0,1]));starts=np.array([oriented[i][0,1] for i in order]);cand=[]
    for a,s in enumerate(segs):
        p=oriented[a];end=p[-1].astype(float);dt=direction(p,False);lo=np.searchsorted(starts,end[1]-6);hi=np.searchsorted(starts,end[1]+max_gap,side='right')
        for pos in range(lo,hi):
            b=order[pos]
            if a==b:continue
            q=oriented[b];dy=float(q[0,1]-end[1])
            if dy < -6 or dy>max_gap:continue
            db=direction(q,True);angle=float(np.degrees(np.arccos(np.clip(np.dot(dt,db),-1,1))))
            if angle>70:continue
            projection=end[0]+dt[0]/max(abs(dt[1]),.2)*max(dy,0);dx=abs(float(q[0,0]-projection))
            if dx>28:continue
            col=float(np.linalg.norm(s.color-segs[b].color))
            if col>90:continue
            cost=.36*dx/28+.28*angle/70+.20*col/90+.12*max(dy,0)/max_gap+.04*(1-s.confidence+1-segs[b].confidence)/2
            cand.append((cost,a,b))
    succ={};pred=set()
    for _,a,b in sorted(cand):
        if a not in succ and b not in pred:succ[a]=b;pred.add(b)
    out=[];seen=set()
    for first in [i for i in order if i not in pred]+order:
        if first in seen:continue
        cur=first;line=[];conf=0.;weight=0.
        while cur not in seen:
            seen.add(cur);part=oriented[cur].tolist()
            if line:
                gap=float(np.linalg.norm(np.subtract(part[0],line[-1])))
                if gap>6:line.append(None)
                line.extend(part if line[-1] is None else part[1:])
            else:line.extend(part)
            conf+=segs[cur].confidence*max(segs[cur].length,1);weight+=max(segs[cur].length,1)
            if cur not in succ:break
            cur=succ[cur]
        length=curve_len(line)
        if length>=min_len and conf/max(weight,1)>=min_conf:out.append((length,line))
    out.sort(key=lambda x:x[0],reverse=True);return [q for _,q in out[:MAX_CURVES]]
def v1_worker(job):
    wid,thr,folder=job;start=time.perf_counter();err=None; infer_meta=OUT/'probability_cache'/'inference_timings.json'; infer_seconds=json.loads(infer_meta.read_text()).get(wid,0.) if infer_meta.is_file() else 0.
    try:curves=v1_predict(wid,thr)
    except Exception:err=traceback.format_exc();curves=[]
    rec={'id':wid,'curves':curves,'error':err,'postprocess_seconds':time.perf_counter()-start};path=Path(folder)/f'{wid}.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(rec,separators=(',',':')));return wid,err
def v2_group_worker(job):
    wid,cfgs,folder=job;start=time.perf_counter();err=None; infer_meta=OUT/'probability_cache'/'inference_timings.json'; infer_seconds=json.loads(infer_meta.read_text()).get(wid,0.) if infer_meta.is_file() else 0.
    try:
        tracks_by_filter={(low,high,mean):v2_tracks(wid,low,high,mean) for low,high,mean in sorted({(cfg['low'],cfg['high'],cfg['mean']) for cfg in cfgs})}
        results=[(cfg,link_v2(tracks_by_filter[(cfg['low'],cfg['high'],cfg['mean'])],cfg['min_len'],cfg['min_conf'],cfg['max_gap'])) for cfg in cfgs]
    except Exception:
        err=traceback.format_exc();results=[(cfg,[]) for cfg in cfgs]
    for cfg,curves in results:
        path=Path(folder)/cfg['name']/f'{wid}.json';path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({'id':wid,'curves':curves,'error':err,'inference_seconds':infer_seconds,'postprocess_seconds':(time.perf_counter()-start)/max(1,len(results))},separators=(',',':')))
    return wid,err

def v2_worker(job):
    wid,cfg,folder,infer_seconds=job;start=time.perf_counter();err=None
    try:
        tracks=v2_tracks(wid,cfg['low'],cfg['high'],cfg['mean'])
        curves=link_v2(tracks,cfg['min_len'],cfg['min_conf'],cfg['max_gap'])
    except Exception:
        err=traceback.format_exc();curves=[]
    record={'id':wid,'curves':curves,'error':err,'inference_seconds':float(infer_seconds),'postprocess_seconds':time.perf_counter()-start}
    path=Path(folder)/f'{wid}.json';path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,separators=(',',':')));temporary.replace(path)
    return wid,err
def read_records(folder,ids):return [json.loads((Path(folder)/f'{wid}.json').read_text()) for wid in ids]
def evaluate(records,details=True):
    sys.path.insert(0,str(RAW))
    import metric
    ids=[r['id'] for r in records];sol=pd.DataFrame([ROWS[x] for x in ids])[['id','curves','zone']]
    sub=pd.DataFrame([{'id':r['id'],'curves':json.dumps(r['curves'],separators=(',',':'))} for r in records])
    per=metric.score_per_well(sol,sub,'id',details=True,n_jobs=8)
    scored={k:v for k,v in per.items() if v is not None};scores=[float(v[0]) for v in scored.values()]
    totals=np.zeros(4);windows=0
    for rec in records:
        row=ROWS[rec['id']];zone=metric._parse_zone(row['zone'])
        native=metric._native_well(row['curves'],json.dumps(rec['curves'],separators=(',',':')),zone,metric.WINDOW) if metric._NATIVE is not None else None
        if native is not None: window_results=native[0]
        else:
            gt=metric._parse_curves(row['curves'],ValueError,'solution');pred=metric._parse_curves(rec['curves'],ValueError,'submission')
            gt_all=metric._Parts(gt);pred_all=metric._Parts(pred);window_results=[]
            for ya in np.arange(np.floor(zone[:,1].min()/metric.WINDOW)*metric.WINDOW,zone[:,3].max(),metric.WINDOW):
                zc=zone.copy();zc[:,1]=np.maximum(zc[:,1],ya);zc[:,3]=np.minimum(zc[:,3],ya+metric.WINDOW);zc=zc[zc[:,3]>zc[:,1]]
                if not len(zc):continue
                g=gt_all.window(zc)
                if not g:continue
                p=pred_all.window(zc);window_results.append(metric._match(g,p))
        for value,pairs,missed,spur in window_results:
            totals += np.array([pairs,missed,spur,value*(pairs+.5*missed+.5*spur)])
            windows += 1
    pw=[]
    for wid,d in scored.items():
        rec=next(r for r in records if r['id']==wid)
        pw.append({'id':wid,'score':float(d[0]),'pairs':float(d[1]),'missed':float(d[2]),'spurious':float(d[3]),'predicted_curves':len(rec['curves']),'seconds':float(rec.get('inference_seconds',0)+rec.get('postprocess_seconds',0))})
    return {'wells':len(records),'scored_wells':len(scores),'curve_pq':float(np.mean(scores)),'median':float(np.median(scores)),'p10':float(np.percentile(scores,10)),'p90':float(np.percentile(scores,90)),'mean_inference_postprocess_seconds':float(np.mean([r.get('inference_seconds',0)+r.get('postprocess_seconds',0) for r in records])),'windows':int(windows),'mean_pairs_per_window':float(totals[0]/max(windows,1)),'mean_missed_per_window':float(totals[1]/max(windows,1)),'mean_spurious_per_window':float(totals[2]/max(windows,1)),'matched_pair_mean_f':float(totals[3]/max(totals[0],1)),'worst_five':sorted(pw,key=lambda x:x['score'])[:5],'per_well':pw,'failed_wells':[{'id':r['id'],'error':r['error']} for r in records if r.get('error')]}

def configs():
    return [{'low':lo,'high':hi,'mean':mean,'min_len':ln,'min_conf':.32,'max_gap':gap,'name':f'lo{lo:.2f}_hi{hi:.2f}_mean{mean:.2f}_len{ln}_conf0.32_gap{gap}'} for lo,hi,mean,ln,gap in itertools.product((.40,.48,.55),V2_HIGH_THRESHOLDS,V2_COMPONENT_MEANS,(50,80,120),(48,80))]
def write_csv(path,records):
    with Path(path).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','curves'])
        for r in records:w.writerow([r['id'],json.dumps(r['curves'],separators=(',',':'))])
def main():
    global ROWS, EPOCH
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);ap.add_argument('--phase',choices=('all','baseline','tune','full'),default='all');ap.add_argument('--n-jobs',type=int,default=8);a=ap.parse_args()
    if os.uname().nodename!='gongweilinux' or os.system('mountpoint -q ./workspace') or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise SystemExit('requires gongweilinux, mounted ./workspace and CUDA BF16')
    torch.set_num_threads(4);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);OUT.mkdir(parents=True,exist_ok=True)
    with (RAW/'train_curves_b12.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    ROWS={r['id']:r for r in rows};ids=sorted(ROWS);missing=[i for i in ids if not (RAW/'train_images_b12'/f'{i}.tif').is_file()]
    if missing:raise RuntimeError(f'missing images {missing[:5]}')
    with torch.serialization.safe_globals([]):ck=torch.load(CKPT,map_location='cpu',weights_only=False)
    if ck['model_config'].get('encoder_name')!='tu-convnext_small':raise ValueError('wrong checkpoint encoder')
    model=Unet(encoder_name='tu-convnext_small',encoder_weights=None,in_channels=3,classes=1);model.load_state_dict(ck['model']);EPOCH=int(ck['epoch']);del ck
    device=torch.device('cuda');model.to(device=device,memory_format=torch.channels_last).eval()
    atomic_json(OUT/'evaluation_config.json',{'checkpoint':str(CKPT),'epoch':EPOCH,'tile':TILE,'stride':STRIDE,'batch':BATCH,'precision':'bfloat16','channels_last':True,'model_eval':not model.training})
    if a.limit:ids=ids[:a.limit]
    small=ids[:min(50,len(ids))]
    infer_times={}
    for n,wid in enumerate(small,1):
        pfile=OUT/'probability_cache'/f'{wid}.npy'
        if not pfile.is_file():
            tick=time.perf_counter();p,origin=infer(model,wid,ROWS[wid],device);cache_prob(wid,p,origin);del p;infer_times[wid]=time.perf_counter()-tick
        else:
            timing_path=OUT/'probability_cache'/'inference_timings.json'; infer_times.update(json.loads(timing_path.read_text()) if timing_path.is_file() else {})
        if n % 10 == 0 or n == len(small): print(f'inference cache {n}/{len(small)} {wid}',flush=True)
    atomic_json(OUT/'probability_cache'/'inference_timings.json',infer_times)
    v1scan=[];v2scan=[];base=None;tuned=None
    with ProcessPoolExecutor(max_workers=a.n_jobs) as pool:
        if a.phase in ('all','baseline'):
            for thr in V1_THRESHOLDS:
                folder=OUT/'step_a_v1_50'/f'thr_{thr:.2f}';jobs=[(wid,thr,str(folder)) for wid in small if not (folder/f'{wid}.json').is_file()]
                list(pool.map(v1_worker,jobs,chunksize=1));recs=read_records(folder,small);r=evaluate(recs);v1scan.append({'pipeline':'exp002+v1','threshold':thr,**{k:r[k] for k in ('curve_pq','mean_spurious_per_window','scored_wells')}});print(f'v1 threshold={thr} pq={r["curve_pq"]:.6f} spurious={r["mean_spurious_per_window"]:.3f}',flush=True)
            pd.DataFrame(v1scan).to_csv(OUT/'step_a_v1_50'/'threshold_scan.csv',index=False);bestv1=max(v1scan,key=lambda x:x['curve_pq']);base=(bestv1,read_records(OUT/'step_a_v1_50'/f'thr_{bestv1["threshold"]:.2f}',small));atomic_json(OUT/'step_a_v1_50'/'report.json',{'best':bestv1,**{k:v for k,v in evaluate(base[1]).items() if k!='per_well'}})
            if a.phase=='baseline':return
        if a.phase in ('all','tune'):
            cfgs=configs()
            groups={}
            for cfg in cfgs:groups.setdefault((cfg['low'],cfg['high'],cfg['mean']),[]).append(cfg)
            group_jobs=[(wid,list(group),str(OUT/'step_b_tuning_50')) for wid in small for group in groups.values() if any(not (OUT/'step_b_tuning_50'/cfg['name']/f'{wid}.json').is_file() for cfg in group)]
            list(pool.map(v2_group_worker,group_jobs,chunksize=1))
            sys.path.insert(0,str(RAW))
            import metric
            solution=pd.DataFrame([ROWS[wid] for wid in small])[['id','curves','zone']]
            for cfg in cfgs:
                folder=OUT/'step_b_tuning_50'/cfg['name'];recs=read_records(folder,small)
                submission=pd.DataFrame([{'id':r['id'],'curves':json.dumps(r['curves'],separators=(',',':'))} for r in recs])
                pq=metric.score(solution,submission,'id',n_jobs=8)
                v2scan.append({'pipeline':'exp002+v2','config':cfg['name'],'low_threshold':cfg['low'],'high_threshold':cfg['high'],'component_mean':cfg['mean'],'min_length':cfg['min_len'],'min_confidence':cfg['min_conf'],'max_gap':cfg['max_gap'],'curve_pq':pq})
            v2scan.sort(key=lambda x:x['curve_pq'],reverse=True);pd.DataFrame(v2scan).to_csv(OUT/'step_b_tuning_50'/'threshold_scan.csv',index=False);bestname=v2scan[0]['config'];bestcfg=next(c for c in cfgs if c['name']==bestname);recs=read_records(OUT/'step_b_tuning_50'/bestname,small);tuned=(bestcfg,recs);best_report=evaluate(recs);atomic_json(OUT/'step_b_tuning_50'/'report.json',{'best_config':bestcfg,'threshold_scan':v2scan,**{k:v for k,v in best_report.items() if k!='per_well'}});print(f'best v2 config={bestname} pq={v2scan[0]["curve_pq"]:.6f}',flush=True)
            if a.phase=='tune':return
        if tuned is None:
            scan=pd.read_csv(OUT/'step_b_tuning_50'/'threshold_scan.csv').to_dict('records');bestname=scan[0]['config'];bestcfg=next(c for c in configs() if c['name']==bestname)
        else:bestcfg=tuned[0]
        full_ids=ids
        final=OUT/'final_cache';jobs=[]
        for n,wid in enumerate(full_ids,1):
            dest=final/f'{wid}.json'
            if dest.is_file():continue
            pfile=OUT/'probability_cache'/f'{wid}.npy'
            if not pfile.is_file():
                tick=time.perf_counter();p,origin=infer(model,wid,ROWS[wid],device);cache_prob(wid,p,origin);del p;infsec=time.perf_counter()-tick
            else:
                timing_path=OUT/'probability_cache'/'inference_timings.json'; infsec=json.loads(timing_path.read_text()).get(wid,0.) if timing_path.is_file() else 0.
            jobs.append((wid,bestcfg,str(final),infsec))
            if len(jobs)>=a.n_jobs:
                futures=[pool.submit(v2_worker,job) for job in jobs]
                for f,(wid2,err) in zip(futures,[f.result() for f in futures]):
                    if err:print(f'WARNING failed well {wid2}: {err}',flush=True)
                    (OUT/'probability_cache'/f'{wid2}.npy').unlink(missing_ok=True);(OUT/'probability_cache'/f'{wid2}.json').unlink(missing_ok=True)
                print(f'full v2 processed through {n}/{len(full_ids)}',flush=True);jobs=[]
        if jobs:
            futures=[pool.submit(v2_worker,(wid2,bestcfg,str(final),infsec)) for wid2,_,_,infsec in jobs]
            for f,(wid2,err) in zip(futures,[f.result() for f in futures]):
                if err:print(f'WARNING failed well {wid2}: {err}',flush=True)
                (OUT/'probability_cache'/f'{wid2}.npy').unlink(missing_ok=True);(OUT/'probability_cache'/f'{wid2}.json').unlink(missing_ok=True)
    records=read_records(OUT/'final_cache',ids);report=evaluate(records);pd.DataFrame(report['per_well']).to_csv(OUT/'per_well.csv',index=False);write_csv(OUT/'b12_predictions.csv',records)
    v1scan=pd.read_csv(OUT/'step_a_v1_50'/'threshold_scan.csv').to_dict('records')
    v2scan=pd.read_csv(OUT/'step_b_tuning_50'/'threshold_scan.csv').to_dict('records')
    if base is None:
        bestv1=max(v1scan,key=lambda item:float(item['curve_pq']));v1report=json.loads((OUT/'step_a_v1_50'/'report.json').read_text())
    else:bestv1=base[0];v1report=evaluate(base[1])
    if tuned is None:
        bestv2=next(c for c in configs() if c['name']==v2scan[0]['config']);v2report=json.loads((OUT/'step_b_tuning_50'/'report.json').read_text())
    else:bestv2=tuned[0];v2report=evaluate(tuned[1])
    v1scan=pd.read_csv(OUT/'step_a_v1_50'/'threshold_scan.csv').to_dict('records')
    v2scan=pd.read_csv(OUT/'step_b_tuning_50'/'threshold_scan.csv').to_dict('records')
    allscan=v1scan+v2scan;pd.DataFrame(allscan).to_csv(OUT/'threshold_scan.csv',index=False)
    finalreport={k:v for k,v in report.items() if k!='per_well'};finalreport.update({'seed':SEED,'checkpoint':str(CKPT),'checkpoint_epoch':EPOCH,'model':'smp.Unet(tu-convnext_small)','model_eval':True,'tile':TILE,'stride':STRIDE,'inference_batch_size':BATCH,'precision':'bfloat16','channels_last':True,'n_jobs':a.n_jobs,'zone_clipping':'metric.py strict rectangle clipping','step_a_v1_50':{'best_threshold':bestv1['threshold'],'curve_pq':bestv1['curve_pq'],'summary':{k:v for k,v in v1report.items() if k!='per_well'}},'step_b_v2_50':{'best_config':bestv2,'summary':{k:v for k,v in v2report.items() if k!='per_well'}},'step_b_v2_full':{k:finalreport[k] for k in ('wells','curve_pq','median','p10','p90','mean_pairs_per_window','mean_missed_per_window','mean_spurious_per_window','matched_pair_mean_f','mean_inference_postprocess_seconds','worst_five','failed_wells')},'b12_wells_total':len(ROWS),'baseline_exp001_50_curve_pq':.2798})
    atomic_json(OUT/'report.json',finalreport);print(json.dumps(finalreport,indent=2),flush=True)
    if report['failed_wells']:raise RuntimeError('failed wells were output as []')
if __name__=='__main__':main()
