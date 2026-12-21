#!/usr/bin/env python3
"""Train the seven-channel multitask U-Net on b01-b11 crop targets."""
from __future__ import annotations
import argparse,csv,json,os,random,sys,time
from pathlib import Path
import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from segmentation_models_pytorch import Unet
from torch.utils.data import Dataset,DataLoader

RAW=Path('./workspace/data'); WORK=Path('./workspace/work'); CROPS=WORK/'crops_b01_b11'; TARGETS=WORK/'multitask_targets/targets'; EXP=WORK/'exp003_multitask'; OLD=WORK/'exp002_multibatch/best.pt'; BATCHES=tuple(f'b{i:02d}' for i in range(1,12)); SEED=42; SIZE=768; EPOCHS=6
csv.field_size_limit(sys.maxsize)

def seed_all(seed=SEED):
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark=True

def atomic_json(p,d):
 t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(d,indent=2)+'\n'); t.replace(p)

class TargetDataset(Dataset):
 def __init__(self,rows,augment):
  self.rows=rows.reset_index(drop=True); self.transform=A.Compose([A.HorizontalFlip(p=.5),A.VerticalFlip(p=.5)],additional_targets={'mask':'mask','orientation':'mask','ori_valid':'mask','instance_id':'mask','embedding_target':'mask','track_x':'mask','zone':'mask'},seed=SEED) if augment else None
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  r=self.rows.iloc[i]
  with Image.open(CROPS/r.image) as im: rgb=np.asarray(im.convert('RGB'))
  p=TARGETS/f"{r.part}_{r.id}_{int(r.crop_index):02d}.npz"
  with np.load(p,allow_pickle=False) as z: d={k:z[k] for k in ('mask','orientation','ori_valid','instance_id','embedding_target','track_x','zone')}
  data={'image':rgb,'mask':d['mask'],'orientation':d['orientation'].transpose(1,2,0),'ori_valid':d['ori_valid'],'instance_id':d['instance_id'],'embedding_target':d['embedding_target'].transpose(1,2,0),'track_x':d['track_x'],'zone':d['zone']}
  if self.transform is not None: data=self.transform(**data)
  image=np.ascontiguousarray(data['image'].transpose(2,0,1),np.float32)/255.; mean=np.asarray([.485,.456,.406],np.float32)[:,None,None]; std=np.asarray([.229,.224,.225],np.float32)[:,None,None]; image=(image-mean)/std
  track=np.asarray(data['track_x'],np.float32)[None,...]/255.0
  image=np.concatenate([image,track],axis=0)
  target=np.concatenate([np.asarray(data['mask'],np.float32)[None],np.asarray(data['orientation'],np.float32).transpose(2,0,1),np.asarray(data['embedding_target'],np.float32).transpose(2,0,1)],axis=0)
  return torch.from_numpy(np.ascontiguousarray(image)),torch.from_numpy(np.ascontiguousarray(target)),torch.from_numpy(np.ascontiguousarray(np.asarray(data['ori_valid'],np.float32)[None])),torch.from_numpy(np.ascontiguousarray(np.asarray(data['instance_id'],np.int64)[None])),torch.from_numpy(np.ascontiguousarray(np.asarray(data['zone'],np.float32)[None]))

def cldice(prob,target,valid):
 def soft_skel(x,steps=3):
  sk=x
  for _ in range(steps): sk=sk*(1-F.max_pool2d(1-sk,3,1,1))
  return sk
 p=soft_skel(prob*valid); t=soft_skel(target*valid); return 1-((2*(p*t).sum((1,2,3))+1)/(p.sum((1,2,3))+t.sum((1,2,3))+1)).mean()

def multitask_loss(out,target,ori_valid,inst,zone):
 zone=zone.float(); mask_t=target[:,0:1]; logits=out[:,0:1].float(); valid=zone
 bce=(F.binary_cross_entropy_with_logits(logits,mask_t,reduction='none')*valid).sum((1,2,3))/valid.sum((1,2,3)).clamp_min(1)
 p=torch.sigmoid(logits)*valid; t=mask_t*valid; dice=1-(2*(p*t).sum((1,2,3))+1)/(p.sum((1,2,3))+t.sum((1,2,3))+1)
 cl=cldice(torch.sigmoid(logits),mask_t,valid)
 ov=ori_valid.float()*valid; pred=F.normalize(out[:,1:3].float(),dim=1); true=F.normalize(target[:,1:3].float(),dim=1); ori=(((pred-true).abs()*ov).sum((1,2,3))/ov.sum((1,2,3)).clamp_min(1)).mean()
 emb=out[:,3:7].float(); emb_loss=[]
 for b in range(emb.shape[0]):
  m=zone[b,0]>0.5; ids=inst[b,0]; means=[]
  for cid in torch.unique(ids[m]):
   if cid<=0: continue
   q=emb[b,:,m&(ids==cid)].T
   if q.shape[0]: means.append(q.mean(0))
  if not means: emb_loss.append(emb[b,:,m].pow(2).mean() if m.any() else emb[b].sum()*0)
  else:
   mu=torch.stack(means); var=F.relu(torch.cdist(emb[b,:,m].T,mu).min(1).values-.5).pow(2).mean()
   if len(mu)>1: dist=F.relu(1.5-torch.pdist(mu)).pow(2).mean()
   else: dist=mu.sum()*0
   emb_loss.append(var+dist+.001*emb[b,:,m].pow(2).mean())
 emb_loss=torch.stack(emb_loss).mean()
 return bce.mean()+dice.mean()+.3*cl+.5*ori+emb_loss,dict(mask_bce=float(bce.mean()),mask_dice=float((1-dice.mean())),cldice=float(1-cl),orientation=float(ori),embedding=float(emb_loss))

def warmstart(model):
 old=torch.load(OLD,map_location='cpu',weights_only=False); old_state=old['model']; new=model.state_dict(); copied=[]; skipped=[]
 for k,v in old_state.items():
  if k=='encoder.model.stem_0.weight':
   if new[k].shape[1]!=4 or v.shape[1]!=3: raise RuntimeError('unexpected stem shapes')
   new[k][:,:3]=v; new[k][:,3]=0; copied.append(k)
  elif k=='segmentation_head.0.weight': new[k][0]=v[0]; copied.append(k)
  elif k=='segmentation_head.0.bias': new[k][0]=v[0]; copied.append(k)
  elif k in new and new[k].shape==v.shape: new[k]=v; copied.append(k)
  else: skipped.append(k)
 model.load_state_dict(new,strict=True)
 expected={'encoder.model.stem_0.weight','segmentation_head.0.weight','segmentation_head.0.bias'}
 if not expected.issubset(copied): raise RuntimeError('warm-start mapping incomplete')
 return {'source':str(OLD),'copied_keys':len(copied),'skipped_keys':skipped,'input_stem':'RGB copied, channel 4 zero','segmentation_head':'old ch0 copied, channels 1-6 freshly initialized'}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=EPOCHS); ap.add_argument('--batch-size',type=int,default=4); ap.add_argument('--grad-accum',type=int,default=4); ap.add_argument('--workers',type=int,default=6); ap.add_argument('--resume',action='store_true'); a=ap.parse_args()
 if os.uname().nodename!='gongweilinux' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise SystemExit('requires gongweilinux CUDA BF16')
 seed_all(); EXP.mkdir(parents=True,exist_ok=True)
 idx=pd.read_csv(CROPS/'crops_index.csv',dtype={'part':str,'id':str});
 if set(idx.part)-set(BATCHES): raise RuntimeError('index includes non b01-b11')
 split=json.loads((WORK/'exp002_multibatch/split.json').read_text()); train=set(split['train_wells']); val=set(split['validation_wells']);
 if train&val or any(w.startswith('b12/') for w in train|val): raise RuntimeError('invalid split')
 keys=np.asarray([f'{p}/{i}' for p,i in zip(idx.part,idx.id)]); known=set(keys); 
 if not train|val <= known: raise RuntimeError('split well absent from index')
 tr=idx[np.isin(keys,list(train))].reset_index(drop=True); va=idx[np.isin(keys,list(val))].reset_index(drop=True)
 for r in idx.itertuples():
  if not (TARGETS/f'{r.part}_{r.id}_{int(r.crop_index):02d}.npz').exists(): raise RuntimeError(f'missing target {r.part}/{r.id}/{r.crop_index}')
 train_loader=DataLoader(TargetDataset(tr,True),batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0,drop_last=False)
 val_loader=DataLoader(TargetDataset(va,False),batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=True,persistent_workers=a.workers>0)
 device=torch.device('cuda'); model=Unet(encoder_name='tu-convnext_small',encoder_weights=None,in_channels=4,classes=7).to(device=device,memory_format=torch.channels_last); warm=warmstart(model)
 enc=[p for n,p in model.named_parameters() if n.startswith('encoder.')]; dec=[p for n,p in model.named_parameters() if not n.startswith('encoder.')]; opt=torch.optim.AdamW([{'params':enc,'lr':5e-5},{'params':dec,'lr':2e-4}],weight_decay=1e-4); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs); scaler=None
 start=1; history=[]; best=float('inf'); best_epoch=0
 if a.resume and (EXP/'last.pt').exists():
  d=torch.load(EXP/'last.pt',map_location='cpu',weights_only=False); model.load_state_dict(d['model']); opt.load_state_dict(d['optimizer']); sch.load_state_dict(d['scheduler']); start=d['epoch']+1; history=d['history']; best=d['best_loss']; best_epoch=d['best_epoch']
 atomic_json(EXP/'model_init.json',warm)
 for epoch in range(start,a.epochs+1):
  t=time.perf_counter(); model.train(); opt.zero_grad(set_to_none=True); sums={}; losses=[]
  for bi,(image,target,ov,inst,zone) in enumerate(train_loader,1):
   image=image.to(device,non_blocking=True,memory_format=torch.channels_last); target=target.to(device,non_blocking=True); ov=ov.to(device,non_blocking=True); inst=inst.to(device,non_blocking=True); zone=zone.to(device,non_blocking=True)
   with torch.amp.autocast('cuda',dtype=torch.bfloat16): out=model(image); loss,parts=multitask_loss(out,target,ov,inst,zone)
   (loss/a.grad_accum).backward()
   if bi%a.grad_accum==0 or bi==len(train_loader): opt.step(); opt.zero_grad(set_to_none=True)
   losses.append(float(loss.detach()));
   for k,v in parts.items(): sums[k]=sums.get(k,0)+v
  model.eval(); vl=[]; vparts={}
  with torch.inference_mode():
   for image,target,ov,inst,zone in val_loader:
    image=image.to(device,non_blocking=True,memory_format=torch.channels_last); target=target.to(device,non_blocking=True); ov=ov.to(device,non_blocking=True); inst=inst.to(device,non_blocking=True); zone=zone.to(device,non_blocking=True)
    with torch.amp.autocast('cuda',dtype=torch.bfloat16): out=model(image); loss,parts=multitask_loss(out,target,ov,inst,zone)
    vl.append(float(loss));
    for k,v in parts.items(): vparts[k]=vparts.get(k,0)+v
  sch.step(); sec=time.perf_counter()-t; rec={'epoch':epoch,'train_loss':float(np.mean(losses)),'val_loss':float(np.mean(vl)),'seconds':sec,'learning_rate_encoder':opt.param_groups[0]['lr'],'learning_rate_decoder':opt.param_groups[1]['lr'],'train_parts':{k:v/len(losses) for k,v in sums.items()},'val_parts':{k:v/len(vl) for k,v in vparts.items()}}; history.append(rec); pd.DataFrame(history).to_csv(EXP/'history.csv',index=False)
  payload={'epoch':epoch,'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sch.state_dict(),'history':history,'best_loss':best,'best_epoch':best_epoch,'model_config':{'architecture':'smp.Unet','encoder_name':'tu-convnext_small','encoder_weights':None,'in_channels':4,'classes':7,'precision':'bfloat16'}}
  if rec['val_loss']<best: best=rec['val_loss']; best_epoch=epoch; payload['best_loss']=best; payload['best_epoch']=best_epoch; torch.save(payload,EXP/'best.pt.tmp'); (EXP/'best.pt.tmp').replace(EXP/'best.pt')
  payload['best_loss']=best; payload['best_epoch']=best_epoch; torch.save(payload,EXP/'last.pt.tmp'); (EXP/'last.pt.tmp').replace(EXP/'last.pt'); print(json.dumps(rec),flush=True)
 summary={'epochs_requested':a.epochs,'epochs_completed':len(history),'best_epoch':best_epoch,'best_val_loss':best,'batch_size':a.batch_size,'gradient_accumulation_steps':a.grad_accum,'effective_batch_size':a.batch_size*a.grad_accum,'train_wells':len(train),'validation_wells':len(val),'train_crops':len(tr),'validation_crops':len(va),'source_batches':list(BATCHES),'b12_read':False,'warm_start':warm,'seconds_per_epoch':[x['seconds'] for x in history]}; atomic_json(EXP/'run_summary.json',summary); print(json.dumps(summary,indent=2))
if __name__=='__main__': raise SystemExit(main())






