"""Stream P5a evaluation without writing dense prediction maps."""
import csv
import inspect
import json
import os
import sys
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parent
PROBE_OUT = Path(os.environ.get('P6C_OUT', str(ROOT)))
PROBE_VARIANT = os.environ.get('P6C_PROBE', '')
WORK = ROOT.parent
GRAPH = WORK/'p4_graph'
DATA = WORK.parent/'data'

sys.path[:0] = [str(GRAPH), str(WORK/'exp004_v2')]
import numpy as np
import torch
import extract_p6 as ex
atoms = ex.atoms
from p4a2_oracle import assign, export, score
from run_p4a import summary, STRATA, distribution

p3d, mot, metric = atoms.p3d, atoms.mot, atoms.metric
probe = p3d.probe
THRESHOLDS = (.35, .45, .50)


def sparse_forward(threshold):
    src = inspect.getsource(p3d.forward)
    original = '(block >= .5) | (region >= .6)'
    assert src.count(original) == 1
    namespace = vars(p3d).copy()
    exec(compile(src.replace(original, f'(block >= {threshold}) | (region >= .6)'), p3d.__file__, 'exec'), namespace)
    return namespace['forward']


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    temp.replace(path)


def atom_score(row, data):
    truth = metric._parse_curves(row['curves'], ValueError, 'solution')
    if data['paths']:
        attribution = assign(data, truth)
        pred, _ = export(data, attribution['groups'], attribution, mode='Full')
        fg = attribution['labels'] >= 0
        good = fg & (attribution['purity'] >= .9)
    else:
        pred, fg, good = [], [], []
    return dict(score(row['id'], truth, pred, data['zone']), nodes=len(data['paths']),
                foreground_atoms=int(np.sum(fg)), fg90_atoms=int(np.sum(good)))


def make_atoms(row, cache, threshold):
    zone = metric._parse_zone(row['zone'])
    active = cache['new'] >= threshold
    active &= mot.mask_zone(active.shape, cache['origin'], zone)
    paths, core, degrees, _ = atoms.atoms(atoms.skeletonize(active))
    paths = [p for p in atoms.split_jumps(paths, cache) if len(p) >= 2] if paths else []
    packed = atoms.pack(paths, core, degrees, cache['origin'], zone, cache) if paths else None
    data = atoms.unpack(packed) if packed is not None else dict(paths=[], zone=zone)
    return atom_score(row, data)


def pool_pixels():
    pool = defaultdict(list)
    pool['background'] = np.zeros(65536, np.int64)
    return pool


def pixel_summary(pool, rows):
    bins = pool['background'].cumsum()
    p90 = np.uint32(np.searchsorted(bins, .9*bins[-1]) << 16).view(np.float32)
    cos = np.concatenate(pool['orientation'])
    report = dict(R4_at_0_5=sum(r['hit'] for r in rows)/sum(r['centers'] for r in rows),
                  foreground=probe.distribution(np.concatenate(pool['foreground'])), background_p90=float(p90),
                  orientation=dict(mean=float(cos.mean()), median=float(np.median(cos))))
    for name in ('intra','near_inter'):
        if pool[name]:
            report[name] = probe.distribution(pool[name])
    if pool['contacts']:
        report['crossing'] = probe.summarize_groups(np.concatenate(pool['contacts']))
    return report


def grouped(rows):
    return dict(oracle=summary(rows), nodes=distribution([r['nodes'] for r in rows]),
                fg90=sum(r['fg90_atoms'] for r in rows)/max(1,sum(r['foreground_atoms'] for r in rows)),
                density={name:summary([r for r in rows if lo <= r['gt_curves'] <= hi])
                         for name,(lo,hi) in STRATA.items()}, wells=rows)




import argparse
import hashlib
import math
import torch.nn.functional as F
TILE, STRIDE, MARGIN, BATCH = probe.TILE, probe.STRIDE, probe.MARGIN, 1
track_tile, unit = probe.track_tile, probe.unit
EMB_DIM = 8

def infer(model, image, zone, origin, probes):
    height, width = image.shape[:2]
    positions = [(x, y) for y in range(0, height, STRIDE) for x in range(0, width, STRIDE)]
    probability = np.empty((height, width), np.float32)
    vectors = np.empty((len(probes), 2 + EMB_DIM), np.float32)
    local = probes - origin
    assert np.all((local >= 0) & (local < [width, height]))
    key = local[:, 1] // STRIDE * math.ceil(width / STRIDE) + local[:, 0] // STRIDE
    order = np.argsort(key, kind='stable')
    cuts = np.searchsorted(key[order], np.arange(len(positions)+1))
    mean = torch.tensor([.485, .456, .406, 0], device='cuda')
    std = torch.tensor([.229, .224, .225, 1], device='cuda')
    for index in range(0, len(positions), BATCH):
        current = positions[index:index+BATCH]
        arrays = np.full((len(current), TILE, TILE, 4), 255, np.uint8)
        for slot, (x, y) in enumerate(current):
            left, top = x-MARGIN, y-MARGIN
            xa, ya = max(0, left), max(0, top)
            patch_rgb = image[ya:top+TILE, xa:left+TILE]
            dx, dy = xa-left, ya-top
            arrays[slot, dy:dy+len(patch_rgb), dx:dx+patch_rgb.shape[1], :3] = patch_rgb
            arrays[slot, :, :, 3] = track_tile(zone, left+origin[0], top+origin[1])
        batch = (torch.from_numpy(arrays).cuda().float() / 255 - mean) / std
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(batch.permute(0, 3, 1, 2))
        indices = order[cuts[index]:cuts[index+len(current)]]
        if len(indices):
            column, row = (local[indices] % STRIDE + MARGIN).T
            lookup = torch.from_numpy(np.stack([key[indices]-index, row, column])).cuda()
            vectors[indices] = output.permute(0, 2, 3, 1)[tuple(lookup)][:, 1:].float().cpu().numpy()
        maps = output[:, 0, MARGIN:-MARGIN, MARGIN:-MARGIN].float().sigmoid().cpu().numpy()
        for prob, (x, y) in zip(maps, current):
            block = probability[y:y+STRIDE, x:x+STRIDE]
            block[:] = prob[:block.shape[0], :block.shape[1]]
    return probability, vectors, len(positions)



def crossing_scores(arms, rgb, baseline, predictions, p2g):
    blocks = np.split(predictions, np.cumsum(list(map(len, arms)))[:-1])
    embedding = np.array([block[:, 2:].mean(0) for block in blocks]).reshape(-1, 4, EMB_DIM)
    orientation = unit(np.array([unit(block[:, :2]).mean(0) for block in blocks])).reshape(-1, 4, 2)
    colors = np.asarray(rgb).reshape(-1, 4, 3)
    def cost(values):
        return np.linalg.norm(values[:, p2g.FIRST] - values[:, p2g.SECOND], axis=-1)
    appearance, vector, axial = cost(colors), cost(embedding), cost(orientation)
    assert np.allclose(appearance, baseline)
    joint = appearance / 120 + vector / 3 + axial / 2
    equal = np.linalg.norm(colors[:, :2].mean(1) - colors[:, 2:].mean(1), axis=1) < 60
    gray = (p2g.p2f.saturation(colors) < .15).all(1)
    return np.column_stack([equal, gray, *[values[:, 2:].mean(1)-values[:, :2].mean(1)
                                           for values in (vector, appearance, joint)]])



def blend_outputs(a, b, mode, embedding):
    if mode == 'solo':
        return b
    w = .65 if mode == 'logit65' else .80
    center = b[:, :1] if PROBE_VARIANT.startswith('v2_center100') else torch.lerp(a[:, :1], b[:, :1], w)
    if mode == 'rescue':
        # Allow the small model to rescue high-confidence misses only.
        center = torch.maximum(b[:, :1], a[:, :1] - math.log(4))
    direction = F.normalize(.8 * F.normalize(b[:,1:3], dim=1) + .2 * F.normalize(a[:,1:3], dim=1), dim=1)
    if embedding == 'concat':
        emb = torch.cat([F.normalize(v[:,3:], dim=1) for v in (a,b)],dim=1) / math.sqrt(2)
    else:
        emb = (a if embedding == 'm5' else b)[:,3:]
    return torch.cat([center,direction,emb],dim=1)


@torch.inference_mode()
def main():
    global EMB_DIM
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('eval','pack'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--mode', choices=('solo','logit65','logit80','rescue'), required=True)
    parser.add_argument('--embedding', choices=('m5','m6','concat'))
    parser.add_argument('--split', choices=('OOF26','dev10'), default='OOF26')
    opts = parser.parse_args()
    if opts.mode == 'solo' and opts.embedding not in (None,'m6'):
        parser.error('solo uses exp006 only')
    embedding = opts.embedding or ('m6' if opts.mode=='solo' else 'm5')
    EMB_DIM = 16 if embedding == 'concat' else 8
    probe.BATCH = 1
    probe.crossing_scores = crossing_scores
    p3d.probe_infer = infer
    with opts.checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=True)
    sys.path.insert(0, str(ROOT))
    from model_exp006_v2 import Exp006
    m6 = Exp006(weights=False)
    m6.load_state_dict(state['model'], strict=True)
    m6.cuda().to(memory_format=torch.channels_last).eval()
    name = f'p6c_{PROBE_VARIANT}_{embedding}_{digest[:12]}' if PROBE_VARIANT else f'{opts.mode}_{embedding}_{digest[:12]}'
    spec = dict(name=name,sha256=digest,epoch=state['epoch'],arch=state['arch'],embedding=embedding,mode=opts.mode)
    del state
    if opts.mode != 'solo':
        m5 = probe.Unet(encoder_name='tu-convnext_small', encoder_weights=None, in_channels=4, classes=11)
        m5.load_state_dict(torch.load(WORK/'exp005_full/best.pt',map_location='cpu',weights_only=True)['model'])
        m5.cuda().to(memory_format=torch.channels_last).eval()
    def blend(x):
        b = m6(x).float()
        if opts.mode == 'solo':
            return b
        return blend_outputs(m5(x).float(), b, opts.mode, embedding)
    if opts.action == 'pack':
        pack_all(blend, spec)
        return
    REPORT = PROBE_OUT / ('p6c_' + PROBE_VARIANT + '_' + embedding + '.json' if PROBE_VARIANT else name + '.json')
    report = json.loads(REPORT.read_text()) if REPORT.exists() else dict(spec=spec)
    assert report['spec']==spec
    results = report.setdefault('measure', {})
    sets = ex.well_sets()
    sample_gt=probe.sample_gt
    refs={r['id']:r for r in json.loads(p3d.p2g.REPORT.read_text())['stage1']['per_well']}
    from contextlib import contextmanager
    @contextmanager
    def geometry_only(wid,zone):
        meta=json.loads((WORK/'exp002_multibatch/eval_b12_v2/probability_cache'/f'{wid}.json').read_text())
        origin=np.array(meta['origin'],dtype=np.int32)
        extent=np.broadcast_to(np.uint8(0),(2,*meta['shape']))
        yield None,None,origin,(extent,np.zeros(2,int)),None
    p3d.p2g.p2f.inputs=geometry_only
    result = results.setdefault(name, {})
    split = opts.split
    if split == 'dev10' and 'OOF26' not in result:
        raise ValueError('Run OOF26 before dev10')
    if split in result:
        return
    model = blend
    entries=sets[split]
    thresholds=(.50,)
    forward = sparse_forward(min(thresholds))
    records = {threshold: [] for threshold in thresholds}
    pool = pool_pixels()
    pixels = []
    with ThreadPoolExecutor(max_workers=min(3, len(thresholds))) as executor:
        for index,(row, part) in enumerate(entries,1):
            cache = {}
            wid = row['id']
            omitted = 0
            def visible_gt(row, pipeline, zone):
                nonlocal omitted
                coords, direction, labels = sample_gt(row, pipeline, zone)
                with probe.Image.open(DATA/f'train_images_{part}'/f'{wid}.tif') as source:
                    low = np.maximum(np.floor(zone[:, :2].min(0)).astype(int)-48, 0)
                    high = np.minimum(np.ceil(zone[:, 2:].max(0)).astype(int)+49, source.size)
                xy = np.rint(coords).astype(int)
                visible = ((xy >= low) & (xy < high)).all(1)
                omitted = int((~visible).sum())
                return coords[visible], direction[visible], labels[visible]
            def capture(model, image, zone, origin, probes):
                base = np.broadcast_to(np.float32(0), image.shape[:2])
                return forward(model, image, zone, origin, probes, origin, base, cache)
            reference = refs[wid] if split == 'dev10' else dict(id=wid, contacts=[])
            with patch.object(probe, 'infer', capture), patch.object(probe, 'sample_gt', visible_gt), patch.object(mot, 'IMAGES', DATA/f'train_images_{part}'):
                pixels.append(probe.well(model, row, reference, p3d.p2g, index, pool))
            pixels[-1]['outside_image_gt_probes'] = omitted
            futures = {t: executor.submit(make_atoms,row,cache,t) for t in thresholds}
            for threshold,future in futures.items():
                records[threshold].append(future.result())
            del cache
            print(name, split, index, wid, {t: records[t][-1]['curve_pq'] for t in thresholds}, flush=True)
    if split == 'OOF26':
        locked = max(thresholds, key=lambda t: grouped(records[t])['oracle']['curve_pq'])
        result['threshold'] = locked
    result[split] = dict(pixels=pixel_summary(pool,pixels), atoms={str(t):grouped(rows) for t,rows in records.items()})
    result[split]['outside_image_gt_probes'] = {r['id']:r['outside_image_gt_probes'] for r in pixels if r['outside_image_gt_probes']}
    if split == 'OOF26':
        result[split]['crossing_reference'] = 'Historical P2g pairing fixtures cover dev10 only.'
    report['status']='complete'
    save(REPORT,report)


def pack_all(model, spec):
    if os.environ.get('P6B_RUN') != spec['name']:
        raise ValueError('Set P6B_RUN to ' + spec['name'])
    ex.ROOT.mkdir(parents=True, exist_ok=True)
    lock = ex.ROOT / 'extract_lock.json'
    config = dict(spec=spec,mode='guard',threshold=.5)
    if lock.exists():
        assert json.loads(lock.read_text()) == config
    else:
        save(lock,config)
    counts = {}
    for split, entries in ex.well_sets().items():
        for row, part in entries:
            wid = row['id']
            output = ex.ROOT / 'packs' / (wid + '.npz')
            if not output.exists():
                zone = metric._parse_zone(row['zone'])
                with patch.object(mot,'IMAGES',DATA/f'train_images_{part}'):
                    image, corner = p3d.read_image(wid,zone)
                cache = {}
                p3d.forward(model,image,zone,corner,np.empty((0,2),np.int64),corner,
                            np.broadcast_to(np.float32(0),image.shape[:2]),cache)
                ex.work(row,zone,cache,('guard',),False)
                del image,cache
            with np.load(output) as data:
                ex.validate_pack(data)
                assert data['embedding'].shape[-1] == EMB_DIM
                counts[wid] = len(data['length'])
            print(split,wid,counts[wid],flush=True)
    assert len(counts)==230
    save(ex.ROOT/'extraction.json',dict(spec=spec,counts=counts))

if __name__ == '__main__':
    main()



