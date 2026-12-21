"""Train the P5b track scoring ensemble from the two P4f well folds."""
from graph_p6 import *
import torch
from audit import binary


def gpu(a):
    return torch.as_tensor(a,device='cuda')


def checkpoint(model,path):
    temp=path.with_suffix('.tmp')
    torch.save(model.state_dict(),temp)
    temp.replace(path)


def normalize(x):
    x=np.clip(x,-65504.,65504.)
    return np.sign(x)*np.log1p(np.abs(x))


def tensors(d,ids):
    return gpu(normalize(d['x'])),gpu(normalize(d['z'][ids].astype('f'))),gpu(d['e'][ids].astype(np.int64))


def shortlist(d,s,k):
    e=d['e']
    rank=topk(e.ravel(),-s.repeat(2),k)//2
    return np.unique(rank)


def mpn_setup():
    d=read_graph('track',TRAIN[0])
    return d['x'].shape[1],d['z'].shape[1]


def tree_scores(w,models):
    return tree_predict(w,read_graph('track',w),models)


def cached_trees(w,models):
    path=ROOT/'track'/'tree'/f'{w}.npz'
    if not path.exists():atomic_npz(path,**dict(zip('neb',tree_scores(w,models))))
    with np.load(path) as f:return [f[k] for k in 'neb']


def train_mpn(fold):
    file=ROOT/'track'/f'mpn{fold}.pt'
    if file.exists():return
    net=Network(*mpn_setup(),width=24).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0013)
    rng=np.random.default_rng(414+fold)
    for epoch in range(4):
        loss_log=[]
        for w in rng.permutation([w for w in TRAIN if FOLDS[w]!=fold]):
            d=read_graph('track',w)
            # Use geometry alone for the shortlist when fitting a fold's network.
            # Opposite-fold tree scores would expose the held-out wells to training.
            ids=np.union1d(shortlist(d,-d['z'][:,0].astype('f'),4),np.flatnonzero(d['ye']))
            if not len(ids):continue
            x,z,e=tensors(d,ids)
            y=(gpu(d['yn'].astype('f')),gpu(d['ye'][ids].astype('f')),gpu(d['yb'][ids].astype('f')))
            opt.zero_grad(set_to_none=True)
            out=net(x,z,e)
            loss=losses(tuple(v.float() for v in out),y,e).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(('nonfinite MPN loss',fold,epoch,w))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            loss_log.append(float(loss.detach()))
        print('MPN',fold,epoch+1,float(np.mean(loss_log)),flush=True)
    checkpoint(net,file)


def cnn_samples(w):
    d=read_graph('track',w)
    e=d['e']
    mask=d['z'][:,0]<=220
    rng=np.random.default_rng(int(w,16))
    ids=[]
    for positive in (True,False):
        pool=np.flatnonzero(mask&(d['ye']==positive))
        if len(pool):ids.extend(rng.choice(pool,min(len(pool),240),replace=False))
    rng.shuffle(ids)
    if len(ids):
        ids=np.asarray(ids,int)
        return e[ids],d['z'][ids,4].astype('f'),d['ye'][ids],d['yb'][ids]


def train_cnn(fold):
    file=ROOT/'track'/f'cnn{fold}.pt'
    if file.exists():return
    net=vision.Net().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    rng=np.random.default_rng(72+fold)
    for epoch in range(3):
        values=[]
        for w in rng.permutation([w for w in TRAIN if FOLDS[w]!=fold]):
            sample=cnn_samples(w)
            if sample is None:continue
            edges,geom,ye,yb=sample
            data=vision.canvas(image(w),geometry(w)[1]['paths'])
            for start in range(0,len(edges),96):
                sl=slice(start,start+96)
                pixels,g=vision.batch(data,edges[sl])
                g=torch.column_stack([g,gpu(geom[sl])])
                if rng.random()<.5:pixels=pixels[:,:,:,[0,1,2,4,3,5]]
                same,bridge=gpu(ye[sl].astype('f')),gpu(yb[sl].astype('f'))
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out=net(pixels,g)
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(out[:,0],same)
                    loss+=(same*torch.nn.functional.binary_cross_entropy_with_logits(out[:,1],bridge,reduction='none')).sum()/same.sum().clamp_min(1)
                loss.backward()
                opt.step()
                values.append(float(loss.detach()))
            del data
        print('CNN 128x128',fold,epoch+1,float(np.mean(values)),flush=True)
    checkpoint(net,file)


def load_nets():
    mpn,cnn=[],[]
    dims=mpn_setup()
    for k in (0,1):
        for name,net,out in (('mpn',Network(*dims,width=24),mpn),('cnn',vision.Net(),cnn)):
            net.load_state_dict(torch.load(ROOT/'track'/f'{name}{k}.pt',map_location='cpu',weights_only=True))
            out.append(net.cuda().eval())
    return mpn,cnn


@torch.inference_mode()
def predict_track(w,trees,nets):
    path=scores_path('track',w)
    if path.exists():return
    d=read_graph('track',w)
    n,s,b=cached_trees(w,trees)
    ix=shortlist(d,-d['z'][:,0].astype('f'),4)
    if not len(ix):
        d['z']=np.empty((0,mpn_setup()[1]),dtype='f')
    x,z,e=tensors(d,ix)
    use=[FOLDS[w]] if w in FOLDS else [0,1]
    mpn,cnn=nets
    mn,ms,mb=[v.cpu().numpy() for v in [torch.stack(ys).mean(0) for ys in zip(*(mpn[k](x,z,e) for k in use))]]
    ms_f=np.zeros(len(s),'f');ms_f[ix]=ms
    mb_f=np.zeros(len(s),'f');mb_f[ix]=mb
    vis_ids=np.intersect1d(shortlist(d,s,3),np.flatnonzero(d['z'][:,0]<=220),assume_unique=True)
    vis=np.zeros(len(s),'f');vis[vis_ids]=1
    cv=np.zeros((len(s),2),'f')
    if len(vis_ids):
        canvas=vision.canvas(image(w),geometry(w)[1]['paths'])
        for start in range(0,len(vis_ids),128):
            j=vis_ids[start:start+128]
            pix,g=vision.batch(canvas,d['e'][j])
            g=torch.column_stack([g,gpu(d['z'][j,4].astype('f'))])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                cv[j]=torch.stack([cnn[k](pix,g) for k in use]).mean(0).cpu().numpy()
        del canvas
    atomic_npz(path,n=n,e=s,b=b,mn=mn,me=ms_f,mb=mb_f,ce=cv[:,0],cb=cv[:,1],vis=vis)
    print('track scores',w,len(s),len(ix),len(vis_ids),flush=True)


def audit_scores(level,params,sources):
    groups={k:[[],[]] for k in 'neb'}
    correct=found=total=0
    for w in VALID:
        d=read_graph(level,w)
        scores=calibrated(level,w,params,sources)
        for k,v in zip('neb',scores):
            mask=d['ye'] if k=='b' else slice(None)
            groups[k][0].append(d['y'+k][mask]);groups[k][1].append(v[mask])
        e=d['e'];rank=topk(e.ravel(),-scores[1].repeat(2),1)//2
        correct+=int(d['ye'][rank].sum());found+=int(d['ye'].sum());total+=int(d['total'])
    out={}
    for k,(y,s) in groups.items():
        y,s=np.concatenate(y),np.concatenate(s)
        out[k]=binary(y,s)
    return dict(**out,port_top1=correct/max(1,2*found),recall=found/max(total,1),found=found,total=total)





