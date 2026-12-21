import json
import time
import resource
import traceback

import torch
from oracle import DATA, ROOT, P, valid, base, join, score, records, metric, np, cv2, sha
from samples import tensor


def predict_windows(net, image, audit):
    height, width = image.shape[:2]
    for start in range(0, height, 384):
        tile = np.full((768, (width+31)//32*32, 3), 255, np.uint8)
        rows = min(768, height-start)
        tile[:rows,:width] = image[start:start+rows,:,::-1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            cls, logits = net(tensor(tile))[-1]
        confidence = cls[0].float().softmax(-1)[:,1]
        masks = logits[0,confidence >= .5,:(rows+3)//4,:(width+3)//4] > 0
        pairs = []
        for mask in masks.cpu().numpy():
            y,x = np.nonzero(mask)
            if len(y) < 8:
                continue
            cells = (y+start//4)*P+x+P//2
            cut = y.searchsorted(96)
            pairs.append((set(cells[:cut].tolist()),set(cells[cut:].tolist())))
        audit['windows'] += 1
        audit['local_masks'] += len(pairs)
        yield pairs


@torch.inference_mode()
def assess(net, record):
    wid, cell, zone, batch = record
    assert wid in valid
    start = time.monotonic()
    image = cv2.imread(str(DATA/f'train_images_b{batch:02d}/{wid}.tif'))
    audit = dict(windows=0, local_masks=0)
    tracks = join(predict_windows(net,image,audit))
    raw_tracks = len(tracks)
    kept = sorted(tracks,key=lambda cells:len(cells),reverse=True)[:300]
    audit.update(raw_tracks=raw_tracks, tracks=len(kept), truncated=raw_tracks-len(kept),
                 inference_seconds=time.monotonic()-start)
    del image
    gt = metric._parse_curves(cell,ValueError,wid)
    pq,matched,missed,spurious = score(wid,gt,metric._parse_zone(zone),kept,4)
    audit.update(pq=pq, matched=matched, missed=missed, spurious=spurious,
                 delta=pq-base[wid], seconds=time.monotonic()-start)
    return audit


def evaluate(net, name, final):
    metadata = json.loads((ROOT/'phase0_oracle.json').read_text())['wells']
    groups = [sorted(w for w in valid if (metadata[w]['n']>=16)==dense) for dense in (True,False)]
    selected = valid if final else set(groups[0][:3]+groups[1][:3])
    results = {}
    report = dict(split_sha256=sha, checkpoint=name, wells=results, threshold=.5)
    for rec in records(selected):
        w = rec[0]
        try:
            row = assess(net,rec)
        except Exception as exc:
            traceback.print_exc()
            row = dict(error=str(exc),pq=0.,delta=-base[w])
            torch.cuda.empty_cache()
        row.update(baseline=base[w],gt_count=metadata[w]['n'])
        results[w] = row
        print(name,w,row,flush=True)
    assert set(results)==selected
    for key,group in zip(('overall','dense','other'),(selected,*groups)):
        ids = sorted(selected.intersection(group))
        report[key] = {field:float(np.mean([results[w][field] for w in ids])) for field in ('pq','baseline','delta')}
    report['failures'] = [w for w,row in results.items() if 'error' in row]
    report['zero_pq'] = [w for w,row in results.items() if row['pq']==0]
    report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tmp = ROOT/(name+'.json.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp.replace(ROOT/(name+'.json'))
    print(name,report['overall'],report['dense'],report['failures'],flush=True)
