import json
import torch
import numpy as np
from oracle import ROOT, valid, records, sha, base
from model import Curves
from evaluate import assess

report = json.loads((ROOT/'final.json').read_text())
state = torch.load(ROOT/'final.pt',map_location='cpu',weights_only=True)
assert state['split'] == sha == report['split_sha256']
net = Curves()
net.load_state_dict(state['ema'])
net.cuda().eval()
rows = report['wells']
assert set(rows) == valid
retry = set(report['failures'])
assert all('more than 300 curves' in rows[w]['error'] for w in retry)
for rec in records(retry):
    w = rec[0]
    row = assess(net,rec)
    row.update(gt_count=rows[w]['gt_count'],baseline=base[w])
    rows[w] = row
    print(w,row,flush=True)
assert all('error' not in row and row['tracks']<=300 for row in rows.values())
for key in ('overall','dense','other'):
    group = [row for row in rows.values() if key=='overall' or (row['gt_count']>=16)==(key=='dense')]
    report[key] = {field:float(np.mean([r[field] for r in group])) for field in ('pq','baseline','delta','missed','spurious','inference_seconds')}
    print(key,report[key])
report.update(step=state['step'],failures=[],zero_pq=[w for w in rows if rows[w]['pq']==0],
              rerun=sorted(retry),policy='300 largest tracks by unique mask cells',
              recheck_peak_reserved=torch.cuda.max_memory_reserved())
(ROOT/'recheck.json').write_text(json.dumps(report,indent=2,allow_nan=False))
