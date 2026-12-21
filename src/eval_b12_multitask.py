#!/usr/bin/env python3
"""Evaluate exp003 multitask predictions on sorted b12 wells (strict limit <=50)."""
from __future__ import annotations
import argparse,csv,json,math,sys,time
from itertools import product
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from segmentation_models_pytorch import Unet
from scipy import ndimage

RAW=Path('./workspace/data'); WORK=Path('./workspace/work'); EXP=WORK/'exp003_multitask'; REPORT=EXP/'eval_50/report_50.json'; SIZE=768; STRIDE=576; BATCH=8
sys.path.insert(0,'./project/src'); sys.path.insert(0,'./workspace/data'); import metric; import eval_b12_v3 as graph
Image.MAX_IMAGE_PIXELS=None

def zone_mask(zone,h,w):
 z=np.zeros((h,w),bool)
 for a,b,c,d in zone:
  x0=max(0,int(math.ceil(a))); x1=min(w,int(math.floor(c))+1); y0=max(0,int(math.ceil(b))); y1=min(h,int(math.floor(d))+1)
  if x0<x1 and y0<y1:z[y0:y1,x0:x1]=1
 return z

def starts(n):
 if n<=SIZE:return [0]
 q=list(range(0,n-SIZE+1,STRIDE));
 if q[-1]!=n-SIZE:q.append(n-SIZE)
 return q

def track_field(zone,h,w):
 f=np.zeros((h,w),np.float32)
 for a,b,c,d in zone:
  xa=max(0,int(math.ceil(a))); xb=min(w,int(math.floor(c))+1); ya=max(0,int(math.ceil(b))); yb=min(h,int(math.floor(d))+1)
  if xa<xb and ya<yb: f[ya:yb,xa:xb]=np.clip((np.arange(xa,xb)-a)/max(c-a,1.0),0,1)[None,:]
 return f

def infer(model,image,device,zone):
 h,w=image.shape[:2]; ys=starts(h); xs=starts(w); windows=[]
 for y in ys:
  for x in xs: windows.append((x,y))
 prob=np.zeros((h,w),np.float32); weight=np.zeros((h,w),np.float32); ori=np.zeros((2,h,w),np.float32); emb=np.zeros((4,h,w),np.float32)
 mean=np.asarray([.485,.456,.406],np.float32); std=np.asarray([.229,.224,.225],np.float32)
 for begin in range(0,len(windows),BATCH):
  batch=[]; current=windows[begin:begin+BATCH]
  for x,y in current:
   tile=image[y:y+SIZE,x:x+SIZE].astype(np.float32).transpose(2,0,1)/255.; tile=(tile-mean[:,None,None])/std[:,None,None]; batch.append(np.concatenate([tile,track_field(zone,image.shape[0],image.shape[1])[y:y+SIZE,x:x+SIZE][None]],axis=0))
  inp=torch.from_numpy(np.ascontiguousarray(np.stack(batch))).to(device,memory_format=torch.channels_last)
  with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16): out=model(inp).float().cpu().numpy()
  for j,(x,y) in enumerate(current):
   p=1/(1+np.exp(-np.clip(out[j,0],-20,20))); sl=(slice(y,y+SIZE),slice(x,x+SIZE)); prob[sl]+=p; weight[sl]+=1; ori[:,sl[0],sl[1]]+=out[j,1:3]; emb[:,sl[0],sl[1]]+=out[j,3:7]
 prob/=np.maximum(weight,1); ori/=np.maximum(weight,1); emb/=np.maximum(weight,1)
 return prob,ori,emb,len(windows)

def convert_predictions(joined):
 curves=[]
 for length,parts in joined:
  curve=[]
  for i,part in enumerate(parts):
   if i: curve.append(None)
   curve.extend([[int(x),int(y)] for x,y in part])
  if len(curve)>=2: curves.append(curve)
 return curves[:300]

def score_one(gt,curves,zone):
 native=metric._native_windows(gt,curves,zone,metric.WINDOW) if metric._NATIVE is not None else None
 if native is None:return None
 results,_=native; return metric._summarize(results,None,False,False),sum(x[1] for x in results),sum(x[2] for x in results),sum(x[3] for x in results),sum(x[0] * x[1] for x in results)

def endpoint_embedding(track, emb):
 out=[]
 for xy,_ in track:
  vals=[]
  for p in (xy[:9],xy[-9:]):
   q=np.rint(p).astype(int); q[:,0]=np.clip(q[:,0],0,emb.shape[2]-1); q[:,1]=np.clip(q[:,1],0,emb.shape[1]-1); vals.append(emb[:,q[:,1],q[:,0]].mean(1))
  out.extend(vals)
 return np.asarray(out,np.float32)

def mt_junction_costs(g, rgb, ori, emb):
 base=graph.junction_costs(g,rgb)
 for node,pairs in list(base.items()):
  costs=[]
  for old,a,b in pairs:
   def desc(port):
    path=g.paths[port//2]; path=path[:9] if port%2==0 else path[-9:][::-1]
    q=g.xy[path]; q[:,0]=np.clip(q[:,0],0,ori.shape[2]-1); q[:,1]=np.clip(q[:,1],0,ori.shape[1]-1)
    vv=ori[:,q[:,1],q[:,0]].mean(1); n=np.linalg.norm(vv); vv=vv/max(n,1e-6)
    ee=emb[:,q[:,1],q[:,0]].mean(1); return vv,ee
   va,ea=desc(a); vb,eb=desc(b); angle=1-abs(float(np.dot(va,vb))); ed=float(np.linalg.norm(ea-eb)); costs.append((old+0.18*angle+0.03*min(ed,10),a,b))
  base[node]=sorted(costs)
 return base

def mt_link_candidates(tracks,rgb,emb):
 pairs,dist,cost=graph.link_candidates(tracks,rgb)
 if len(pairs)==0:return pairs,dist,cost
 desc=endpoint_embedding(tracks,emb); keep=[]
 for i,(a,b) in enumerate(pairs):
  ea,eb=desc[int(a)],desc[int(b)]; cost[i]+=0.03*min(float(np.linalg.norm(ea-eb)),10); keep.append(i)
 return pairs,np.asarray(dist),np.asarray(cost)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=50); ap.add_argument('--thresholds',default='0.50,0.60,0.70'); ap.add_argument('--batch',type=int,default=BATCH); a=ap.parse_args()
 if not (1<=a.limit<=50): raise SystemExit('--limit must be between 1 and 50')
 ids_rows=[]; csv.field_size_limit(sys.maxsize)
 with (RAW/'train_curves_b12.csv').open(newline='') as f: ids_rows=sorted(csv.DictReader(f),key=lambda r:r['id'])[:a.limit]
 if len(ids_rows)!=a.limit: raise RuntimeError('b12 has fewer rows than requested')
 model=Unet(encoder_name='tu-convnext_small',encoder_weights=None,in_channels=4,classes=7)
 d=torch.load(EXP/'best.pt',map_location='cpu',weights_only=False); model.load_state_dict(d['model']); device=torch.device('cuda'); model.to(device=device,memory_format=torch.channels_last).eval()
 thresholds=tuple(float(x) for x in a.thresholds.split(',')); records=[]; start=time.perf_counter(); infer_seconds=0
 for n,row in enumerate(ids_rows,1):
  wid=row['id']; zone=json.loads(row['zone']); gt=metric._parse_curves(row['curves'],ValueError,'solution')
  with Image.open(RAW/'train_images_b12'/f'{wid}.tif') as im: image=np.asarray(im.convert('RGB'))
  t=time.perf_counter(); prob,ori,emb,nwin=infer(model,image,device,zone); infer_seconds+=time.perf_counter()-t; zm=zone_mask(zone,*prob.shape)
  well=[]
  for thr in thresholds:
   mask=(prob>=thr)&zm; sk=graph.skeletonize(mask); g=graph.skeleton_graph(sk); junctions=mt_junction_costs(g,image,ori,emb)
   for spur,maxgap in product((8,14),(60,100)):
    tracks=graph.tracks_from(g,image,spur,junctions); candidates=mt_link_candidates(tracks,image,emb); joined=graph.link(tracks,candidates,maxgap); curves=graph.dedupe(joined,(0,0)); scores=score_one(gt,curves,np.asarray(zone,float));
    if scores is None: rec={'curve_pq':None,'pairs':0,'missed':0,'spurious':0}
    else: rec={'curve_pq':scores[0],'pairs':scores[1],'missed':scores[2],'spurious':scores[3]}
    well.append((thr,spur,maxgap,rec,len(curves)))
  records.append({'id':wid,'windows':nwin,'inference_seconds':time.perf_counter()-t,'configs':well}); print(json.dumps({'progress':n,'total':a.limit,'id':wid,'windows':nwin,'inference_seconds':records[-1]['inference_seconds']}),flush=True)
 configs=[]
 for thr,spur,maxgap in product(thresholds,(8,14),(60,100)):
  vals=[]
  for r in records:
   rec=next(x[3] for x in r['configs'] if x[0]==thr and x[1]==spur and x[2]==maxgap); vals.append(rec)
  scores=[x['curve_pq'] for x in vals if x['curve_pq'] is not None]; configs.append({'threshold':thr,'spur_len':spur,'max_gap':maxgap,'wells':len(vals),'curve_pq':float(np.mean(scores)) if scores else None,'mean_pairs':float(np.mean([x['pairs'] for x in vals])),'mean_missed':float(np.mean([x['missed'] for x in vals])),'mean_spurious':float(np.mean([x['spurious'] for x in vals]))})
 result={'complete':len(records)==a.limit,'requested_wells':a.limit,'finished_wells':len(records),'well_ids':[r['id'] for r in ids_rows],'strict_limit':a.limit<=50,'sliding_window':{'size':SIZE,'stride':STRIDE,'batch':a.batch,'bf16':True},'baseline_exp002_v1_thr_0.60':{'curve_pq':0.367070,'pairs':2.954,'missed':2.630,'spurious':6.257,'matched_f':0.8978},'configs':configs,'records':records,'inference_seconds':infer_seconds,'wall_seconds':time.perf_counter()-start}
 REPORT.parent.mkdir(parents=True,exist_ok=True); tmp=REPORT.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2)+'\\n'); tmp.replace(REPORT); print(json.dumps(result,indent=2)); return 0 if result['complete'] else 2
if __name__=='__main__': raise SystemExit(main())







