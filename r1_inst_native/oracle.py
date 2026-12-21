import csv, hashlib, json, sys, random, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1]/'data'
sys.path.insert(0,str(DATA))
import metric
cv2.setNumThreads(1)
raw = (ROOT/'split.json').read_bytes()
sha = hashlib.sha256(raw).hexdigest()
split = json.loads(raw)
base = json.loads((ROOT/'base.json').read_text())
train, valid = map(set,(split['train153'],split['OOF26']))
assert len(train)==153 and len(valid)==26 and not train & valid
assert valid==set(base) and train|valid==set(json.loads((ROOT/'ids.json').read_text()))
assert abs(np.mean(list(base.values()))-.7156244521241355)<1e-10
P = 1<<20

def records(ids):
    csv.field_size_limit(150000000)
    for i in range(1,12):
        with (DATA/f'train_curves_b{i:02d}.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                if row['id'] in ids:
                    yield row['id'],row['curves'],row['zone'],i

def raster(parts,r):
    arrays = [(p//r).astype(np.int32) for p in parts]
    lo = np.min([a.min(0) for a in arrays],0)
    hi = np.max([a.max(0) for a in arrays],0)
    canvas = np.zeros(tuple((hi-lo+1)[::-1]),np.uint8)
    cv2.polylines(canvas,[a-lo for a in arrays],False,1,1,cv2.LINE_8)
    y,x = np.nonzero(canvas)
    return (y+lo[1])*P+x+lo[0]+P//2

def trace(mask,r):
    remaining = set(mask)
    curve = []
    moves = [P,1,-1,-P,P+1,P-1,-P+1,-P-1]
    while remaining:
        seed = remaining.pop()
        arms = []
        for _ in range(2):
            at = seed
            arm = []
            while True:
                for delta in moves:
                    if at+delta in remaining:
                        at += delta
                        remaining.remove(at)
                        arm.append(at)
                        break
                else:
                    break
            arms.append(arm)
        if not any(arms):
            continue
        path = np.array(arms[0][::-1]+[seed]+arms[1])
        xy = np.stack([path%P-P//2,path//P],1)*r+r//2
        if curve:
            curve.append(None)
        curve.extend(xy.tolist())
    return curve

def join(windows):
    tracks,previous = [],[]
    for pairs in windows:
        links = {}
        if previous and pairs:
            dice = np.array([[2*len(a & b)/max(1,len(a)+len(b)) for b,_ in pairs] for a,_ in previous])
            ix,jx = linear_sum_assignment(-dice)
            links = {j:previous[i][1] for i,j in zip(ix,jx) if dice[i,j]>.4}
        previous = []
        for j,(left,right) in enumerate(pairs):
            idx = links.get(j,len(tracks))
            if idx==len(tracks):
                tracks.append(set())
            tracks[idx].update(left,right)
            previous.append((right,idx))
    return tracks

def stitch(masks,h,r):
    stride = h//(2*r)*P
    rng = random.Random(175)
    def windows():
        for start in range(min(a[0] for a in masks)//stride*stride,max(a[-1] for a in masks)+1,stride):
            pairs = []
            for a in masks:
                i,j,k = a.searchsorted([start,start+stride,start+2*stride])
                if k>i:
                    pairs.append((set(a[i:j].tolist()),set(a[j:k].tolist())))
            rng.shuffle(pairs)
            yield pairs
    return join(windows())

def score(wid,gt,zone,tracks,r):
    pred = [c for a in tracks if (c:=trace(a,r))]
    parsed = metric._parse_curves(pred,metric.ParticipantVisibleError,wid)
    return list(map(float,metric.score_well(gt,parsed,zone,details=True,chunk=metric.WINDOW)))

def evaluate(record):
    wid,cell,z,i = record
    gt = metric._parse_curves(cell,ValueError,wid)
    zone = metric._parse_zone(z)
    out = dict(id=wid,batch=i,n=len(gt),counts={},scores={})
    for h in (512,768):
        counts = defaultdict(int)
        for parts in gt:
            bins = set()
            for part in parts:
                y = part[:,1]//(h//2)
                bins.update(range(int(y.min())-1,int(y.max())+1))
            for b in bins:
                if b>=0:
                    counts[b]+=1
        out['counts'][str(h)] = max(counts.values(),default=0)
    if wid in valid:
        for r in (4,2):
            masks = [raster(parts,r) for parts in gt]
            for h in (512,768):
                tracks = stitch(masks,h,r)
                values = score(wid,gt,zone,tracks,r)
                out['scores'][f'{h}/{r}'] = values+[len(tracks)]
            if min(out['scores'][f'{h}/{r}'][0] for h in (512,768))<.96:
                out[f'unstitched{r}'] = score(wid,gt,zone,[a.tolist() for a in masks],r)[0]
    return out

def main():
    print('split',sha, len(train&valid))
    wells = {}
    with ProcessPoolExecutor(4) as pool:
        pending=[]
        for rec in records(valid|train):
            pending.append(pool.submit(evaluate,rec))
            if len(pending)>=8:
                row=pending.pop(0).result()
                wells[row['id']]=row
                print(len(wells),row['id'],row['scores'])
        for job in pending:
            row=job.result()
            wells[row['id']]=row
    assert set(wells)==valid|train
    stats={}
    for key in ['512/4','768/4','512/2','768/2','base']:
        groups=[sorted(valid),sorted(w for w in valid if wells[w]['n']>=16),sorted(w for w in valid if wells[w]['n']<16)]
        stats[key]=[float(np.mean([base[w] if key=='base' else wells[w]['scores'][key][0] for w in group])) for group in groups]
    counts={h:[max(wells[w]['counts'][h] for w in group) for group in (train,valid)] for h in ('512','768')}
    print(stats,counts)
    report=dict(split_sha256=sha,stats=stats,counts=counts,wells=wells)
    (ROOT/'phase0_oracle.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
