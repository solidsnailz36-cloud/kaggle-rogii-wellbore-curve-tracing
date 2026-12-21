"""Stream new-front-end atom packs without staging dense predictions."""
import csv
import json
import multiprocessing as mp
import os
import shutil
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

for name in ('OMP','OPENBLAS','MKL','NUMEXPR'):
    os.environ[name + '_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
GRAPH = WORK/'p4_graph'
DATA = WORK.parent/'data'
sys.path.insert(0, str(GRAPH))

import numpy as np
import torch
import extract_tracklets_v2 as atoms
from p4a2_oracle import assign, export, score
from run_p4a import summary, distribution
from cleanup_p5b import save

p3d, mot, metric = atoms.p3d, atoms.mot, atoms.metric


def well_sets():
    ledger = json.loads((GRAPH/'p4b_gnn/stream.json').read_text())['pool']
    folds = json.loads((GRAPH/'p4f_trackgraph/folds.json').read_text())
    internal = {p.stem for p in (GRAPH/'p4g2_sweetspot/scan').glob('*.json')}
    train = set(folds)
    assert len(internal) == 26 and len(train) == 154 and not train & internal
    assert (train | internal) <= ledger.keys()
    csv.field_size_limit(100_000_000)
    sets = {'OOF26': [], 'dev10': [], 'OOF154': [], 'val40': []}
    for wid in sorted(train | internal):
        part, offset = (ledger[wid][k] for k in ('part', 'offset'))
        assert part in {f'b{i:02}' for i in range(1, 12)}
        with (DATA/f'train_curves_{part}.csv').open('rb') as stream:
            stream.seek(offset)
            read_id, curves, zone = next(csv.reader([stream.readline().decode()]))
        assert read_id == wid
        sets['OOF26' if wid in internal else 'OOF154'].append((dict(id=wid, curves=curves, zone=zone),part))
    b12 = mot.first_rows(50)
    assert len(b12) == 50 and all(r['id'] not in (train | internal) for r in b12)
    sets['dev10'] = [(r,'b12') for r in b12[:10]]
    sets['val40'] = [(r,'b12') for r in b12[10:]]
    return sets


def axes(cache, xy):
    query = xy[:,1].astype(np.int64)*cache['new'].shape[1] + xy[:,0]
    index = np.searchsorted(cache['keys'],query)
    if len(index):
        assert len(cache['keys']) and max(index) < len(cache['keys'])
        assert np.array_equal(cache['keys'][index],query)
    values = cache['axes'][index].astype(np.float32)
    return values/np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-6)


def split_turns(paths, cache):
    """Cut sharp persistent changes supported by the learned direction field."""
    if not paths:
        return paths
    lengths = np.array(list(map(len,paths)))
    stops = lengths.cumsum()
    xy = np.concatenate(paths)
    pixels = axes(cache,xy)
    sums = np.vstack((np.zeros((1,2)), pixels.cumsum(0,dtype=np.float64)))
    loc = np.arange(len(xy))
    good = loc[(loc-np.repeat(stops-lengths,lengths)>=9) & (np.repeat(stops,lengths)-loc>=9)]
    before = xy[good-1]-xy[good-8]
    after = xy[good+7]-xy[good]
    heading = (atoms.unit(before)*atoms.unit(after)).sum(1)
    left = atoms.unit(sums[good]-sums[good-7])
    right = atoms.unit(sums[good+7]-sums[good])
    strength = 1-(left*right).sum(1)
    signal = np.zeros(len(xy))
    signal[good] = np.where((heading < .5) & (strength > .65), strength, 0)
    cuts = np.flatnonzero((signal>0)&(signal==atoms.maximum_filter1d(signal,15)))
    cuts = cuts[np.diff(cuts,prepend=-15)>=8]
    return np.split(xy,np.union1d(stops[:-1],cuts))


def validate_pack(data):
    assert data['embedding'].shape == (len(data['length']),3,8)
    assert data['axis'].shape == (len(data['length']),3,2)
    assert np.isfinite(data['axis']).all() and np.isfinite(data['embedding']).all()


def pack_paths(paths, cache, core, degrees, zone):
    data = atoms.pack(paths,core,degrees,cache['origin'],zone,cache)
    xy = np.concatenate([atoms.orient(p) for p in paths])
    n = data['length']
    start = n.cumsum()-n
    end = start+n-1
    sample = np.column_stack([start,(start+end)//2,end])
    # Match the embedding's endpoint and midpoint sampling locations.
    first = np.minimum(np.maximum(sample-[0,6,11],start[:,None]),np.maximum(start,end-11)[:,None])
    step = np.arange(12)
    slots = np.minimum(first[...,None]+step,end[:,None,None])
    weights = step < n[:,None,None]
    orientation = axes(cache,xy)[slots]
    data['axis'] = ((orientation*weights[...,None]).sum(2)/weights.sum(2)[...,None]).astype(np.float16)
    validate_pack(data)
    return data


def measure(row,data):
    truth = metric._parse_curves(row['curves'],ValueError,'solution')
    node = atoms.unpack(data)
    attribution = assign(node,truth)
    pred,_ = export(node,attribution['groups'],attribution,mode='Full')
    fg = attribution['labels']>=0
    return dict(score(row['id'],truth,pred,node['zone']), nodes=len(node['paths']),
                fg=int(fg.sum()), fg90=int((fg & (attribution['purity']>=.9)).sum()))


def work(row, zone, cache, modes, trial):
    p3d.cv2.setNumThreads(1)
    paths,core,degrees,_ = atoms.atoms(atoms.skeletonize((cache['new']>=.50)&mot.mask_zone(cache['new'].shape,cache['origin'],zone)))
    assert paths, row['id']
    paths = [p for p in atoms.split_jumps(paths,cache) if len(p)>=2]
    records = {}
    for mode in modes:
        selected = paths if mode == 'p4f' else split_turns(paths,cache)
        data = pack_paths(selected,cache,core,degrees,zone)
        out = ROOT/'packs'/f"{row['id']}.npz"
        if trial:
            out = ROOT/'trial'/mode/out.name
            records[mode] = measure(row,data)
        out.parent.mkdir(parents=True,exist_ok=True)
        temp = out.with_suffix('.partial.npz')
        np.savez_compressed(temp,**data)
        temp.replace(out)
    return records


def aggregate(rows):
    return dict(oracle=summary(rows), nodes=distribution([r['nodes'] for r in rows]),
                fg90=sum(r['fg90'] for r in rows)/max(1,sum(r['fg'] for r in rows)),wells=rows)


@torch.inference_mode()
def main():
    assert os.path.ismount('./workspace')
    sets = well_sets()
    if '--check' in sys.argv:
        assert len({r['id'] for entries in sets.values() for r,_ in entries}) == 230
        fake = dict(new=np.zeros((6,3)),keys=np.array([4,8]),axes=np.array([[0,2],[3,0]]))
        np.testing.assert_array_equal(axes(fake,np.array([[1,1],[2,2]])),[[0,1],[1,0]])
        print('CPU checks passed', {k:len(v) for k,v in sets.items()})
        return
    model = p3d.probe.Unet(encoder_name='tu-convnext_small',encoder_weights=None,in_channels=4,classes=11)
    state = torch.load(WORK/'exp005_full/best.pt',map_location='cpu',weights_only=True)
    assert state['variant']=='ema' and state['epoch']==4, (state['variant'],state['epoch'])
    model.load_state_dict(state['model'],strict=True)
    del state
    model.cuda().to(memory_format=torch.channels_last).eval()
    p3d.cv2.setNumThreads(1)
    trial_file = ROOT/'extract_lock.json'
    modes = ('p4f','guard')
    with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as pool:
        def extract(entries, chosen, trial):
            pending = deque()
            records = {mode:[] for mode in chosen}
            def finish():
                wid, job = pending.popleft()
                for mode,row in job.result().items():
                    records[mode].append(row)
                    save(ROOT/'trial'/mode/f'{wid}.json',row)
                print('atoms',wid,'trial' if trial else 'locked',flush=True)
            for row, part in entries:
                wid = row['id']
                if trial and all((ROOT/'trial'/m/f'{wid}.json').exists() and (ROOT/'trial'/m/f'{wid}.npz').exists() for m in chosen):
                    for m in chosen:
                        records[m].append(json.loads((ROOT/'trial'/m/f'{wid}.json').read_text()))
                    continue
                if not trial and (ROOT/'packs'/f'{wid}.npz').exists():
                    continue
                cache = {}
                zone = metric._parse_zone(row['zone'])
                with patch.object(mot,'IMAGES',DATA/f'train_images_{part}'):
                    image, corner = p3d.read_image(wid,zone)
                limit = 3 if image.shape[0]*image.shape[1]>18_000_000 else 6
                while len(pending)>=limit:
                    finish()
                p3d.forward(model,image,zone,corner,np.empty((0,2),np.int64),corner,
                            np.broadcast_to(np.float32(0),image.shape[:2]),cache)
                pending.append((wid,pool.submit(work,row,zone,cache,chosen,trial)))
            while pending:
                finish()
            return {mode:aggregate(rows) for mode,rows in records.items()} if trial else None
        if trial_file.exists():
            lock = json.loads(trial_file.read_text())
        else:
            oof = extract(sets['OOF26'],modes,True)
            # Guard is eligible only at comparable solver scale, and must improve the OOF oracle.
            eligible = (np.median([r['nodes'] for r in oof['guard']['wells']]) <=
                        1.15*np.median([r['nodes'] for r in oof['p4f']['wells']]))
            chosen = max(modes if eligible else modes[:1],key=lambda mode:oof[mode]['oracle']['curve_pq'])
            dev = extract(sets['dev10'],modes,True)
            lock = dict(mode=chosen,threshold=.50,OOF26=oof,dev10_read_only=dev,guard_eligible=bool(eligible))
            save(trial_file,lock)
        chosen = lock['mode']
        print('OOF26 locked',chosen,flush=True)
        (ROOT/'packs').mkdir(exist_ok=True)
        for split in ('OOF26','dev10'):
            for row,_ in sets[split]:
                dest = ROOT/'packs'/f"{row['id']}.npz"
                if not dest.exists():
                    shutil.copy2(ROOT/'trial'/chosen/dest.name,dest.with_suffix('.partial.npz'))
                    dest.with_suffix('.partial.npz').replace(dest)
        for split in ('OOF154','val40'):
            extract(sets[split],(chosen,),False)
    sizes = {}
    for split, entries in sets.items():
        for row,_ in entries:
            path = ROOT/'packs'/f"{row['id']}.npz"
            with np.load(path,allow_pickle=False) as data:
                validate_pack(data)
                sizes[row['id']] = len(data['length'])
    disk = sum(p.stat().st_size for p in (ROOT/'packs').glob('*.npz'))
    assert len(sizes) == 230 and disk < 5_000_000_000
    save(ROOT/'extraction.json',dict(mode=chosen,count=len(sizes),pack_bytes=disk,
         nodes={s:distribution([sizes[r['id']] for r,_ in v]) for s,v in sets.items()}))


if __name__=='__main__':
    main()

