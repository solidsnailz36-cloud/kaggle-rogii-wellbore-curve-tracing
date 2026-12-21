#!/usr/bin/env python3
"""Generate compressed multitask targets for the existing b01-b11 crops."""
from __future__ import annotations
import argparse, csv, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from scipy import ndimage
try:
    import cv2
except ImportError:
    cv2 = None

RAW = Path('./workspace/data')
WORK = Path('./workspace/work')
CROPS = WORK / 'crops_b01_b11'
OUT = WORK / 'multitask_targets'
BATCHES = tuple(f'b{i:02d}' for i in range(1, 12))
SIZE = 768
CSV_FIELDS = ['part','id','crop_index','kind','profile','image','curve_mask','zone_mask','x0','y0','positive_pixels','zone_pixels']
np.set_printoptions(suppress=True)
csv.field_size_limit(sys.maxsize)
_CURVE_CACHE = {}


def atomic_save_npz(path: Path, arrays: dict[str, np.ndarray], metadata: dict):
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays, metadata=np.asarray(json.dumps(metadata, separators=(',', ':'))))
    tmp.replace(path)


def parse_polyline(curve):
    segments, current = [], []
    for point in curve:
        if point is None:
            if len(current) >= 2: segments.append(np.asarray(current, dtype=np.float32))
            current = []
        else:
            p = np.asarray(point, dtype=np.float32)
            if p.shape == (2,) and np.isfinite(p).all(): current.append(p)
    if len(current) >= 2: segments.append(np.asarray(current, dtype=np.float32))
    return segments


def resample_segment(points):
    deltas = np.diff(points, axis=0)
    lengths = np.sqrt((deltas * deltas).sum(axis=1))
    if not len(lengths): return np.empty((0,2), np.float32), np.empty((0,2), np.float32)
    cumulative = np.r_[0., np.cumsum(lengths)]
    total = float(cumulative[-1])
    if total <= 0: return points[:1].copy(), np.zeros((1,2),np.float32)
    sample = np.arange(0., total + 0.01, 1., dtype=np.float32)
    x = np.interp(sample, cumulative, points[:,0]); y = np.interp(sample, cumulative, points[:,1])
    tangent = np.empty((len(sample),2), np.float32)
    tangent[:,0] = np.gradient(x); tangent[:,1] = np.gradient(y)
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent /= np.maximum(norm, 1e-6)
    return np.column_stack((x,y)).astype(np.float32), tangent


def draw_points(coords, shape):
    h,w=shape
    if len(coords) == 0:
        return np.empty((0,2),np.int32)
    rounded=np.rint(np.asarray(coords,dtype=np.float32)).astype(np.int32)
    keep=(rounded[:,0]>=0)&(rounded[:,0]<w)&(rounded[:,1]>=0)&(rounded[:,1]<h)
    if not np.any(keep):
        return np.empty((0,2),np.int32)
    return np.unique(rounded[keep][:,::-1],axis=0)


def build_target(row, curves, zones, source_mask, shape):
    h,w=shape; x0,y0=int(row['x0']),int(row['y0']); ch, cw=SIZE,SIZE
    center=np.zeros((ch,cw),np.uint8); ori=np.zeros((2,ch,cw),np.float32); valid=np.zeros((ch,cw),np.uint8)
    inst=np.zeros((ch,cw),np.uint8); curve_pixels=[]; endpoint_pixels=[]
    k=min(len(curves),254)
    for cid, curve in enumerate(curves[:k],1):
        for si, points in enumerate(parse_polyline(curve)):
            coords,tangent=resample_segment(points)
            pix=draw_points(coords,(h,w))
            if not len(pix): continue
            pix[:,0]-=y0; pix[:,1]-=x0
            keep=(pix[:,0]>=0)&(pix[:,0]<ch)&(pix[:,1]>=0)&(pix[:,1]<cw)
            pix=pix[keep]
            if not len(pix): continue
            # nearest sampled tangent after rounding
            rounded=np.rint(coords).astype(np.int32)
            tan_by={ (int(yy-y0),int(xx-x0)): tangent[j] for j,(xx,yy) in enumerate(rounded) if 0<=int(yy-y0)<ch and 0<=int(xx-x0)<cw }
            curve_pixels.append((cid,pix,tan_by))
            if si==0 or (si>0 and (points is not None)):
                endpoint_pixels.append(pix[0]); endpoint_pixels.append(pix[-1])
            center[pix[:,0],pix[:,1]]=1
            for yy,xx in pix:
                t=tan_by.get((int(yy),int(xx)))
                if t is not None:
                    c,s=float(t[0]*t[0]-t[1]*t[1]),float(2*t[0]*t[1])
                    ori[:,yy,xx]=[c,s]
                if inst[yy,xx]==0: inst[yy,xx]=cid
    # Preserve valid source instance ids, then fill missing centerline pixels by nearest curve.
    raw=source_mask[max(0,y0):min(h,y0+ch),max(0,x0):min(w,x0+cw)]
    cropped=np.zeros((ch,cw),np.uint8)
    oy=max(0,-y0); ox=max(0,-x0); cropped[oy:oy+raw.shape[0],ox:ox+raw.shape[1]]=raw
    existing=(cropped>0)&(cropped<=k)
    existing_ids=cropped.copy(); inst[existing]=existing_ids[existing]
    center_mask=center>0
    masked_count=int(np.count_nonzero(center_mask & (cropped==0)))
    # Assign any visible mask pixel to its nearest traced curve within 4px, without extending across nulls.
    if curve_pixels:
        labelled=np.zeros((ch,cw),np.uint8)
        for cid,pix,_ in curve_pixels: labelled[pix[:,0],pix[:,1]]=cid
        dist, inds=ndimage.distance_transform_edt(labelled==0, return_indices=True)
        fill=(cropped>0)&(labelled==0)&(dist<=4.5)
        labelled[fill]=labelled[tuple(inds[:,fill])]
        inst[(inst==0)&(labelled>0)]=labelled[(inst==0)&(labelled>0)]
    # Null endpoints and curve crossings within 4px invalidate orientation.
    invalid=np.zeros((ch,cw),bool)
    yy,xx=np.ogrid[:ch,:cw]
    for p in endpoint_pixels:
        py,px=int(p[0]),int(p[1]); invalid |= (yy-py)**2+(xx-px)**2 <= 16
    for i,(cid,pix,_) in enumerate(curve_pixels):
        own=np.zeros((ch,cw),bool); own[pix[:,0],pix[:,1]]=1
        other=np.zeros((ch,cw),bool)
        for cid2,pix2,_ in curve_pixels:
            if cid2!=cid: other[pix2[:,0],pix2[:,1]]=1
        if other.any(): invalid[own & (ndimage.distance_transform_edt(~other)<=4.0)]=True
    valid[(center_mask)&(~invalid)&(ori[0]!=0)]=1
    # Include centerline pixels with vertical double-angle cos exactly zero.
    valid[(center_mask)&(~invalid)&(np.linalg.norm(ori,axis=0)>0)]=1
    track=np.zeros((ch,cw),np.uint8); overlap=0
    for rect in zones:
        if len(rect)!=4: continue
        left,top,right,bottom=map(float,rect)
        xa=max(0,int(math.ceil(left-x0))); xb=min(cw,int(math.floor(right-x0))+1)
        ya=max(0,int(math.ceil(top-y0))); yb=min(ch,int(math.floor(bottom-y0))+1)
        if xa>=xb or ya>=yb: continue
        width=max(right-left,1.0)
        values=np.clip(np.rint(1+(np.arange(xa,xb)+x0-left)/width*254),1,255).astype(np.uint8)
        old=track[ya:yb,xa:xb]; overlap += int(np.count_nonzero(old))
        put=old==0; expanded=np.broadcast_to(values[None,:],old.shape); old[put]=expanded[put]
        track[ya:yb,xa:xb]=old
    zone_mask=np.zeros((ch,cw),bool)
    for rect in zones:
        left,top,right,bottom=map(float,rect); xa=max(0,int(math.ceil(left-x0))); xb=min(cw,int(math.floor(right-x0))+1); ya=max(0,int(math.ceil(top-y0))); yb=min(ch,int(math.floor(bottom-y0))+1)
        if xa<xb and ya<yb: zone_mask[ya:yb,xa:xb]=1
    # instance IDs are only meaningful in zone pixels and visible mask.
    inst[~zone_mask]=0; center[~zone_mask]=0; valid[~zone_mask]=0; ori[:,~zone_mask]=0; track[~zone_mask]=0
    emb=np.zeros((4,ch,cw),np.float16)
    for cid in range(1,k+1):
        ys,xs=np.where(inst==cid)
        if len(xs):
            # stable normalized coordinates, giving discriminative head useful gradients.
            emb[0,ys,xs]=np.float16((xs-xs.mean())/max(1.,xs.std()))
            emb[1,ys,xs]=np.float16((ys-ys.mean())/max(1.,ys.std()))
            emb[2,ys,xs]=np.float16(cid/k)
            emb[3,ys,xs]=np.float16(1.)
    meta={'part':row['part'],'id':row['id'],'crop_index':int(row['crop_index']),'x0':x0,'y0':y0,'shape':[ch,cw],'curves':k,'masked_centerline_pixels':masked_count,'visible_existing_ids':int(np.count_nonzero(existing)),'filled_instance_pixels':int(np.count_nonzero((inst>0)&(cropped>0)&(~existing))), 'orientation_invalid_pixels':int(np.count_nonzero(center_mask & ~valid.astype(bool))), 'track_overlap_pixels':overlap, 'track_overlap_rule':'first rectangle in CSV order wins'}
    return {'mask':center,'orientation':ori.astype(np.float16),'ori_valid':valid,'instance_id':inst,'embedding_target':emb,'track_x':track,'zone':zone_mask.astype(np.uint8)},meta


def process_well(job):
    part,wid,rows=job; tick=time.perf_counter(); outdir=OUT/'targets'; outdir.mkdir(parents=True,exist_ok=True)
    if part not in _CURVE_CACHE:
        with (RAW/f'train_curves_{part}.csv').open(newline='') as f:
            _CURVE_CACHE[part]={r['id']:r for r in csv.DictReader(f)}
    record=_CURVE_CACHE[part].get(wid)
    if record is None: raise ValueError(f'missing curve row {part}/{wid}')
    curves=json.loads(record['curves']); zones=json.loads(record['zone'])
    with Image.open(RAW/f'train_masks_{part}'/f'{wid}.png') as im: source_mask=np.asarray(im.convert('L'),dtype=np.uint8)
    done=generated=failed=0; stats=[]
    for row in rows:
        path=outdir/f"{part}_{wid}_{int(row['crop_index']):02d}.npz"
        if path.exists():
            try:
                with np.load(path,allow_pickle=False) as z:
                    if z['mask'].shape==(SIZE,SIZE) and z['track_x'].shape==(SIZE,SIZE): done+=1; continue
            except Exception: pass
        try:
            arrays,meta=build_target(row,curves,zones,source_mask,source_mask.shape)
            atomic_save_npz(path,arrays,meta); stats.append(meta); generated+=1
        except Exception as e:
            failed+=1; stats.append({'error':repr(e),'crop_index':int(row['crop_index'])})
    return part,wid,done,generated,failed,stats,time.perf_counter()-tick


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--wells-per-batch',type=int,default=0); ap.add_argument('--limit-wells',type=int,default=0)
    a=ap.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    index_path=CROPS/'crops_index.csv'
    with index_path.open(newline='') as f: rows=list(csv.DictReader(f))
    if set(r['part'] for r in rows)-set(BATCHES): raise ValueError('crop index contains b12 or unsupported part')
    wells={}
    for r in rows:
        if not (0<=int(r['crop_index'])<6): raise ValueError('crop_index out of range')
        wells.setdefault((r['part'],r['id']),[]).append(r)
    if any(len(v)!=6 for v in wells.values()): raise ValueError('every indexed well must have six crops')
    jobs=[]
    for part in BATCHES:
        source=[]
        with (RAW/f'train_curves_{part}.csv').open(newline='') as f: source=[r['id'] for r in csv.DictReader(f)]
        indexed={wid for p,wid in wells if p==part}
        if indexed-set(source): raise ValueError(f'index wells outside {part} CSV')
        for wid in sorted(indexed)[:a.wells_per_batch or None]: jobs.append((part,wid,wells[(part,wid)]))
    if a.limit_wells: jobs=jobs[:a.limit_wells]
    counts={'wells':0,'reused':0,'generated':0,'failed':0,'seconds':0.,'batches':{}}
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1,a.workers)) as ex:
        for n,result in enumerate(ex.map(process_well,jobs),1):
            part,wid,reused,generated,failed,stats,seconds=result; counts['wells']+=1; counts['reused']+=reused; counts['generated']+=generated; counts['failed']+=failed; counts['seconds']+=seconds
            b=counts['batches'].setdefault(part,{'wells':0,'reused':0,'generated':0,'failed':0,'seconds':0.}); b['wells']+=1; b['reused']+=reused; b['generated']+=generated; b['failed']+=failed; b['seconds']+=seconds
            if n%25==0 or n==len(jobs): print(json.dumps({'progress':n,'total':len(jobs),'counts':counts}),flush=True)
    counts['wall_seconds']=time.perf_counter()-started; counts['source_batches']=list(BATCHES); counts['crop_count']=len(rows); counts['target_dir']=str(OUT/'targets'); counts['target_format']='npz compressed; arrays mask,orientation,ori_valid,instance_id,embedding_target,track_x,zone';
    tmp=OUT/'generation_summary.json.tmp'; tmp.write_text(json.dumps(counts,indent=2)+'\n'); tmp.replace(OUT/'generation_summary.json'); print(json.dumps(counts,indent=2))
    if counts['failed']: return 2
    return 0
if __name__=='__main__': raise SystemExit(main())






