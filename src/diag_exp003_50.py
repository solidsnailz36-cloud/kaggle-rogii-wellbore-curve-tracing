#!/usr/bin/env python3
"""Exp003 b12 first-50 v1 low-threshold diagnostic with resumable caches."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
START = time.perf_counter()
ROOT = Path('./workspace')
RAW = ROOT / 'data'
EXP = ROOT / 'work/exp003_multitask'
OUT = EXP / 'eval_50'
CACHE = OUT / 'diag_v1_lowthr_cache'
REPORT = OUT / 'diag_v1_lowthr.json'
CHECKPOINT = EXP / 'best.pt'
TILE, STRIDE, BATCH = 768, 576, 8
THRESHOLDS = (.15, .25, .35, .45)
EXPECTED_IDS = (
    'f0341602', 'f0380104', 'f03a9c39', 'f0458a46', 'f04c9484',
    'f05006c6', 'f06260f9', 'f0658fff', 'f07c1a02', 'f07f1c03',
    'f08db1c4', 'f0b46671', 'f0c0bbef', 'f0c3fadf', 'f0cabf86',
    'f0dcd3eb', 'f0ea226b', 'f0eadf41', 'f0f9f86f', 'f0fcb077',
    'f0ff31f5', 'f107033c', 'f10b0232', 'f12944ac', 'f12f4f22',
    'f13b90d0', 'f146524d', 'f1476066', 'f16a0f5c', 'f17006da',
    'f1769f4a', 'f17fc553', 'f1814437', 'f182713b', 'f182da6e',
    'f186d295', 'f18a1c4c', 'f1bc2c1e', 'f1deb901', 'f1e0f911',
    'f1e2331f', 'f1e5ec36', 'f1ee2331', 'f2091ad8', 'f21405a0',
    'f214cd83', 'f216bb3c', 'f23737dd', 'f257c504', 'f2611dd4',
)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_array(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        np.save(handle, value, allow_pickle=False)
    temporary.replace(path)


def event(stage, **fields):
    print(json.dumps({'stage': stage, 'elapsed_seconds': time.perf_counter() - START, **fields}), flush=True)


def starts(length):
    if length <= TILE:
        return [0]
    positions = list(range(0, length - TILE + 1, STRIDE))
    if positions[-1] != length - TILE:
        positions.append(length - TILE)
    return positions


def stamp(path):
    info = path.stat()
    return {'path': str(path), 'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}


def split_evidence(ids):
    split_path = ROOT / 'work/exp002_multibatch/split.json'
    split = json.loads(split_path.read_text())
    train, val = set(split['train_wells']), set(split['validation_wells'])
    allowed = {f'b{i:02d}' for i in range(1, 12)}
    assert len(train) == len(split['train_wells']) and len(val) == len(split['validation_wells'])
    assert not train & val
    assert {key.split('/')[0] for key in train | val} <= allowed
    overlap = sorted({key.split('/')[1] for key in train | val} & set(ids))
    assert not overlap, overlap
    index_path = ROOT / 'work/crops_b01_b11/crops_index.csv'
    index = pd.read_csv(index_path, dtype={'id': str, 'part': str})
    keys = set(index['part'] + '/' + index['id'])
    assert train | val <= keys
    assert set(index.part) <= allowed
    summary_path = EXP / 'run_summary.json'
    summary = json.loads(summary_path.read_text())
    assert summary['b12_read'] is False and set(summary['source_batches']) == allowed
    assert (len(train), len(val)) == (summary['train_wells'], summary['validation_wells'])
    return {'split_file': str(split_path), 'seed': split['seed'], 'split_unit': split['split_unit'],
            'train_fraction': split['train_fraction'], 'validation_fraction': split['validation_fraction'],
            'train_wells': len(train), 'validation_wells': len(val), 'overlap_wells': 0,
            'source_batches': sorted(allowed), 'crop_index': str(index_path),
            'crop_index_source_batches': sorted(index.part.unique()), 'crop_index_wells': len(keys),
            'b12_keys_in_split': 0, 'b12_id_overlap': overlap,
            'run_summary': str(summary_path), 'run_summary_b12_read': summary['b12_read'],
            'train_source': './project/src/train_exp003_multitask.py',
            'enforced_training_checks': ['index parts b01-b11', 'train/validation disjoint',
                                         'b12 prefixes rejected', 'split wells present in crop index']}


def track_tile(zone, x, y, height, width):
    field = np.zeros((height, width), np.float32)
    for a, b, c, d in zone:
        left, right = max(x, math.ceil(a)), min(x + width, math.floor(c) + 1)
        top, bottom = max(y, math.ceil(b)), min(y + height, math.floor(d) + 1)
        if left < right and top < bottom:
            values = np.clip((np.arange(left, right) - a) / max(c - a, 1.0), 0, 1)
            field[top-y:bottom-y, left-x:right-x] = values[None, :]
    return field


def validate_coordinates(row, size):
    width, height = size
    gt = metric._parse_curves(row['curves'], ValueError, 'solution')
    zone = metric._parse_zone(row['zone'])
    points = np.concatenate([part for curve in gt for part in curve])
    inside = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    assert inside.any()
    sample = metric._parse_curves([[[10, 10], [10, 20], None, [10, 100], [10, 110]]], ValueError, 'test')
    sampled = np.concatenate([metric._sample(part) for part in sample[0]])
    assert not ((sampled[:, 1] > 20) & (sampled[:, 1] < 100)).any()
    local = np.rint(points[inside][:1000]).astype(np.int64) - np.asarray([7, 9])
    assert np.array_equal(local + np.asarray([7, 9]), np.rint(points[inside][:1000]).astype(np.int64))
    return {'image_width': width, 'image_height': height, 'raw_gt_vertices': len(points),
            'gt_vertices_inside_image': int(inside.sum()), 'gt_min_xy': points.min(0).tolist(),
            'gt_max_xy': points.max(0).tolist(), 'zone_rectangles': zone.tolist(),
            'null_gap_resampling_test': True, 'nonzero_origin_roundtrip_test': True}


def infer(model, image, row):
    height, width = image.shape[:2]
    zone = json.loads(row['zone'])
    positions = [(y, x) for y in starts(height) for x in starts(width)]
    total = np.zeros((height, width), np.float32)
    denominator = np.zeros((height, width), np.float32)
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    torch.cuda.synchronize()
    begin = time.perf_counter()
    forward_seconds = 0.0
    model.eval()
    for offset in range(0, len(positions), BATCH):
        current = positions[offset:offset+BATCH]
        tiles = np.full((len(current), TILE, TILE, 3), 255, np.uint8)
        tracks = np.zeros((len(current), TILE, TILE), np.float32)
        for i, (y, x) in enumerate(current):
            th, tw = min(TILE, height-y), min(TILE, width-x)
            tiles[i, :th, :tw] = image[y:y+th, x:x+tw]
            tracks[i, :th, :tw] = track_tile(zone, x, y, th, tw)
        rgb = torch.from_numpy(tiles.transpose(0, 3, 1, 2).copy()).to('cuda', memory_format=torch.channels_last).float().div_(255)
        rgb.sub_(mean).div_(std)
        track = torch.from_numpy(tracks[:, None]).to('cuda')
        inputs = torch.cat((rgb, track), dim=1).contiguous(memory_format=torch.channels_last)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = model(inputs)
        probabilities = logits[:, 0].float().sigmoid().cpu().numpy()
        forward_seconds += time.perf_counter() - tick
        if offset == 0:
            assert logits.shape == (len(current), 7, TILE, TILE)
            assert not model.training and torch.isfinite(logits).all()
            if row['id'] == EXPECTED_IDS[0]:
                reference = mt.track_field(zone, min(height, TILE), min(width, TILE))
                assert np.array_equal(tracks[0, :reference.shape[0], :reference.shape[1]], reference)
                xx, yy = 17, 123
                shifted = [[a-xx, b-yy, c-xx, d-yy] for a,b,c,d in zone]
                assert np.allclose(track_tile(zone, xx, yy, 31, 47), mt.track_field(shifted, 31, 47), atol=1e-7)
                event('model_and_input_validated', id=row['id'], input_shape=list(inputs.shape),
                      output_shape=list(logits.shape), output_dtype=str(logits.dtype), model_eval=True,
                      track_field_matches_existing_inference=True, nonzero_tile_offset_test=True)
        for i, (y, x) in enumerate(current):
            th, tw = min(TILE, height-y), min(TILE, width-x)
            total[y:y+th, x:x+tw] += probabilities[i, :th, :tw]
            denominator[y:y+th, x:x+tw] += 1
        if offset == 0 or (offset+BATCH) % 80 == 0 or offset+BATCH >= len(positions):
            event('inference_tiles', id=row['id'], tiles_done=min(offset+BATCH, len(positions)), tiles_total=len(positions))
    assert (denominator > 0).all()
    total /= denominator
    assert np.isfinite(total).all() and total.min() >= 0 and total.max() <= 1
    seconds = time.perf_counter() - begin
    return total, {'inference_seconds': seconds, 'forward_and_copy_seconds': forward_seconds,
                   'tiles': len(positions), 'tiles_per_second': len(positions)/seconds,
                   'image_megapixels_per_second': height*width/1e6/seconds,
                   'origin': [0, 0], 'shape': [height, width], 'overlap_aggregation': 'uniform mean'}


def centerline_mask(row, shape, origin=(0, 0)):
    mask = np.zeros(shape, bool)
    zone = metric._parse_zone(row['zone'])
    gt = metric._parse_curves(row['curves'], ValueError, 'solution')
    counts = {'sampled_1px_points': 0, 'samples_inside_zone': 0, 'zone_samples_outside_image': 0}
    for curve in gt:
        for part in curve:
            points = metric._sample(part)
            counts['sampled_1px_points'] += len(points)
            keep = np.zeros(len(points), bool)
            for a,b,c,d in zone:
                keep |= (points[:,0] >= a) & (points[:,0] <= c) & (points[:,1] >= b) & (points[:,1] <= d)
            counts['samples_inside_zone'] += int(keep.sum())
            xy = np.rint(points[keep]).astype(np.int64) - np.asarray(origin)
            valid = (xy[:,0] >= 0) & (xy[:,0] < shape[1]) & (xy[:,1] >= 0) & (xy[:,1] < shape[0])
            counts['zone_samples_outside_image'] += int((~valid).sum())
            xy = xy[valid]
            mask[xy[:,1], xy[:,0]] = True
    mask &= v1.zone_mask(row, origin, shape)
    counts['unique_gt_centerline_pixels_inside_zone_and_image'] = int(mask.sum())
    return mask, counts


def probability_blocks(record):
    folder = CACHE / record['id']
    probability = np.load(folder/'probability.npy', mmap_mode='r')
    packed = np.load(folder/'gt_centerline_packed.npy', mmap_mode='r')
    width = probability.shape[1]
    for start in range(0, probability.shape[0], 2048):
        end = min(start+2048, probability.shape[0])
        gt = np.unpackbits(packed[start:end], axis=1, count=width).astype(bool)
        zone = v1.zone_mask(ROWS[record['id']], (0, start), (end-start, width))
        bits = np.ascontiguousarray(probability[start:end], dtype=np.float32).view(np.uint32)
        yield {'gt_centerline': bits[gt & zone], 'background': bits[zone & ~gt]}


def high_histograms(record):
    histograms = {name: np.zeros(65536, np.int64) for name in ('gt_centerline', 'background')}
    for block in probability_blocks(record):
        for name, values in block.items():
            histograms[name] += np.bincount((values >> 16).astype(np.int64), minlength=65536)
    path = CACHE/record['id']/'probability_histograms.npz'
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as handle:
        np.savez(handle, **histograms)
    temporary.replace(path)


def exact_distributions(records):
    names = ('gt_centerline', 'background')
    if not records:
        return {name: {'count': 0, 'p10': None, 'p50': None, 'p90': None} for name in names}
    highs = {name: np.zeros(65536, np.int64) for name in names}
    for record in records:
        with np.load(CACHE/record['id']/'probability_histograms.npz') as hist:
            for name in highs:
                highs[name] += hist[name]
    plans, lows = {}, {}
    for name, hist in highs.items():
        count = int(hist.sum())
        cumulative = np.cumsum(hist)
        plans[name] = []
        lows[name] = {}
        if count == 0:
            continue
        for q in (.1, .5, .9):
            rank = (count-1)*q
            ranks = (math.floor(rank), math.ceil(rank))
            bins = [int(np.searchsorted(cumulative, r, side='right')) for r in ranks]
            plans[name].append((rank, ranks, bins))
            for high in bins:
                lows[name].setdefault(high, np.zeros(65536, np.int64))
    for record in records:
        for block in probability_blocks(record):
            for name, bits in block.items():
                high_bits = bits >> 16
                for high, histogram in lows[name].items():
                    selected = bits[high_bits == high] & 65535
                    histogram += np.bincount(selected.astype(np.int64), minlength=65536)
    result = {}
    for name, hist in highs.items():
        result[name] = {'count': int(hist.sum()), 'p10': None, 'p50': None, 'p90': None}
        cumulative = np.cumsum(hist)
        for label, (rank, ranks, bins) in zip(('p10', 'p50', 'p90'), plans[name]):
            values = []
            for r, high in zip(ranks, bins):
                before = int(cumulative[high-1]) if high else 0
                low = int(np.searchsorted(np.cumsum(lows[name][high]), r-before, side='right'))
                value = np.array([(high << 16) | low], np.uint32).view(np.float32)[0]
                values.append(float(value))
            result[name][label] = values[0] + (rank-ranks[0])*(values[1]-values[0])
    return result


def official_score(row, curves):
    started = time.perf_counter()
    zone = metric._parse_zone(row['zone'])
    predicted_json = json.dumps(curves, separators=(',', ':'))
    sums = []
    original_assign = metric._assign

    def capture_assign(matrix, n_gt, n_pred):
        rr, cc = metric.linear_sum_assignment(-matrix)
        accepted = matrix[rr, cc] >= metric.PAIR_F_MIN
        sums.append((float(matrix[rr, cc][accepted].sum()), int(accepted.sum())))
        return original_assign(matrix, n_gt, n_pred)

    metric._assign = capture_assign
    try:
        native = metric._native_well(row['curves'], predicted_json, zone, metric.WINDOW) if metric._NATIVE is not None else None
        backend = 'official_native'
        if native is not None:
            results = native[0]
        else:
            backend = 'official_python'
            sums.clear()
            gt = metric._Parts(metric._parse_curves(row['curves'], ValueError, 'solution'))
            pred = metric._Parts(metric._parse_curves(predicted_json, metric.ParticipantVisibleError, 'submission'))
            results = []
            for ya in np.arange(math.floor(zone[:,1].min()/metric.WINDOW)*metric.WINDOW, zone[:,3].max(), metric.WINDOW):
                z = zone.copy()
                z[:,1] = np.maximum(z[:,1], ya)
                z[:,3] = np.minimum(z[:,3], ya+metric.WINDOW)
                z = z[z[:,3] > z[:,1]]
                if not len(z):
                    continue
                gg = gt.window(z)
                if gg:
                    results.append(metric._match(gg, pred.window(z)))
    finally:
        metric._assign = original_assign
    total_pairs = sum(int(item[1]) for item in results)
    assert total_pairs == sum(item[1] for item in sums)
    totals = np.sum(np.asarray(results, float)[:,1:], axis=0) if results else np.zeros(3)
    sum_f = math.fsum(item[0] for item in sums)
    return {'curve_pq': float(np.mean([item[0] for item in results])) if results else None,
            'windows': len(results), 'pairs': int(totals[0]), 'missed': int(totals[1]), 'spurious': int(totals[2]),
            'mean_pairs_per_window': float(totals[0]/len(results)) if results else None,
            'mean_missed_per_window': float(totals[1]/len(results)) if results else None,
            'mean_spurious_per_window': float(totals[2]/len(results)) if results else None,
            'sum_matched_f': sum_f, 'num_matched_pairs': total_pairs,
            'matched_pair_mean_f': sum_f/total_pairs if total_pairs else None,
            'window_results': [list(item) for item in results], 'scoring_seconds': time.perf_counter()-started,
            'metric_backend': backend}


def small_sample_validation(row, probability, image):
    height = min(1600, probability.shape[0])
    local = probability[:height]
    zone_mask = v1.zone_mask(row, (0, 0), local.shape)
    curves = v1.link_v1(v1.v1_segments(local, zone_mask, image[:height], .25, 0, 0))
    zone = metric._parse_zone(row['zone'])
    zone[:,3] = np.minimum(zone[:,3], height-1)
    zone = zone[zone[:,3] > zone[:,1]]
    test_row = dict(row, zone=json.dumps(zone.tolist()))
    detail = official_score(test_row, curves)
    solution = pd.DataFrame([test_row])[['id','curves','zone']]
    submission = pd.DataFrame([{'id': row['id'], 'curves': json.dumps(curves)}])
    public = metric.score(solution, submission, 'id', chunk=1600, n_jobs=1)
    assert abs(public-detail['curve_pq']) < 1e-12
    per = metric.score_per_well(solution, submission, 'id', details=True, chunk=1600, n_jobs=1)[row['id']]
    assert np.allclose(per, [detail['curve_pq'], detail['mean_pairs_per_window'], detail['mean_missed_per_window'], detail['mean_spurious_per_window']], atol=1e-12, rtol=0)
    gt_mask, _ = centerline_mask(test_row, local.shape)
    assert gt_mask.any() and zone_mask.any()
    return {'id': row['id'], 'rows': height, 'threshold': .25, 'predicted_curves': len(curves),
            'public_score': public, 'public_score_per_well': list(per), 'api_agreement': True,
            'gt_pixels': int(gt_mask.sum()), 'probability_origin': [0,0],
            'probability_shape': list(probability.shape), 'postprocess_source': v1.__file__,
            'metric_file': metric.__file__, 'metric_window': metric.WINDOW,
            'metric_pair_f_min': metric.PAIR_F_MIN, 'metric_tolerance': metric.TAU}


def threshold_summary(records, threshold):
    entries = [r['thresholds'][f'{threshold:.2f}'] for r in records if f'{threshold:.2f}' in r.get('thresholds', {})]
    scored = [entry for entry in entries if entry['curve_pq'] is not None]
    windows = sum(entry['windows'] for entry in entries)
    pairs = sum(entry['pairs'] for entry in entries)
    missed = sum(entry['missed'] for entry in entries)
    spurious = sum(entry['spurious'] for entry in entries)
    sum_f = math.fsum(entry['sum_matched_f'] for entry in entries)
    return {'threshold': threshold, 'completed_wells': len(entries), 'scored_wells': len(scored),
            'curve_pq': float(np.mean([entry['curve_pq'] for entry in scored])) if scored else None,
            'windows': windows, 'pairs': pairs, 'missed': missed, 'spurious': spurious,
            'mean_pairs_per_window': pairs/windows if windows else None,
            'mean_missed_per_window': missed/windows if windows else None,
            'mean_spurious_per_window': spurious/windows if windows else None,
            'sum_matched_f': sum_f, 'num_matched_pairs': pairs,
            'matched_pair_mean_f': sum_f/pairs if pairs else None,
            'postprocess_seconds': sum(entry['postprocess_seconds'] for entry in entries),
            'scoring_seconds': sum(entry['scoring_seconds'] for entry in entries)}


def publish(report, records, status, distributions=False):
    report.update({'status': status, 'complete': len(records) == 50 and all(len(r.get('thresholds',{})) == 4 for r in records),
                   'completed_probability_wells': len(records),
                   'completed_wells': sum(len(r.get('thresholds',{})) == 4 for r in records),
                   'completed_ids': [r['id'] for r in records if len(r.get('thresholds',{})) == 4],
                   'records': records, 'thresholds': [threshold_summary(records, threshold) for threshold in THRESHOLDS],
                   'run_wall_seconds': time.perf_counter()-START,
                   'cumulative_inference_seconds': sum(r['inference']['inference_seconds'] for r in records),
                   'cumulative_well_processing_seconds': sum(r.get('well_processing_seconds',0) for r in records)})
    if distributions:
        report['probability_distributions'] = exact_distributions(records)
        report['probability_distribution_completed_wells'] = len(records)
        report['run_wall_seconds'] = time.perf_counter()-START
    atomic_json(REPORT, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--budget-seconds', type=float, default=180)
    args = parser.parse_args()
    if args.limit != 50:
        parser.error('--limit must equal 50; the fixed diagnostic cohort is the sorted first 50 b12 IDs')
    if args.budget_seconds < 0:
        parser.error('--budget-seconds must be nonnegative; zero resumes through all 50 wells')
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    lock = (CACHE/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original_init = (EXP/'model_init.json').read_text()
    print('MODEL_INIT_JSON_BEGIN', flush=True)
    print(original_init, end='' if original_init.endswith('\n') else '\n', flush=True)
    print('MODEL_INIT_JSON_END', flush=True)
    assert os.uname().nodename == 'gongweilinux'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert (metric.WINDOW, metric.STEP, metric.PAIR_F_MIN, metric.TAU) == (1600, 1.0, .5, 4.0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(42)
    csv.field_size_limit(sys.maxsize)
    with (RAW/'train_curves_b12.csv').open(newline='') as handle:
        all_rows = sorted(csv.DictReader(handle), key=lambda row: row['id'])
    assert len({r['id'] for r in all_rows}) == len(all_rows)
    rows = all_rows[:50]
    ids = [row['id'] for row in rows]
    assert tuple(ids) == EXPECTED_IDS and len(ids) == args.limit
    global ROWS
    ROWS = {row['id']: row for row in rows}
    evidence = split_evidence([row['id'] for row in all_rows])
    shapes = []
    for row in rows:
        with Image.open(RAW/'train_images_b12'/f"{row['id']}.tif") as image:
            width, height = image.size
        shapes.append({'id': row['id'], 'width': width, 'height': height,
                       'tiles': len(starts(height))*len(starts(width))})
    config = {'checkpoint': stamp(CHECKPOINT), 'b12_csv': stamp(RAW/'train_curves_b12.csv'),
              'well_ids': ids, 'tile': TILE, 'stride': STRIDE, 'batch': BATCH,
              'precision': 'bfloat16', 'model_eval': True, 'in_channels': 4, 'classes': 7,
              'probability_channel': 0, 'activation': 'sigmoid', 'probability_dtype': 'float32',
              'origin': [0,0], 'image_extent': 'full source image', 'overlap': 'uniform mean',
              'track_channel': 'eval_b12_multitask.track_field equivalent tile-local calculation',
              'thresholds': list(THRESHOLDS), 'cache_version': 1}
    config_path = CACHE/'configuration.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, 'cache configuration differs'
    else:
        atomic_json(config_path, config)
    previous = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    report = {'requested_wells': 50, 'well_ids': ids, 'b12_total_wells': len(all_rows),
              'configuration': config, 'model_init_raw': original_init, 'split_evidence': evidence,
              'image_shapes_and_tiles': shapes, 'total_tiles': sum(item['tiles'] for item in shapes),
              'probability_statistics_method': 'Independent official 1px arc-length resampling of every non-null GT part; continuous zone inclusion; nearest source pixel by numpy.rint; unique pixels intersected with image and zone. Background is all zone pixels excluding the union of every GT centerline pixel. Exact float32 p10/p50/p90, numpy linear interpolation convention, two-pass radix counts.',
              'metric_method': 'Official 1600-row windows, F>=0.5 Hungarian, equal window average within each well, equal well average PQ; pairs/missed/spurious summed over windows then divided by all scored windows; matched F captured directly from official assignment matrices and summed over all pairs.',
              'log_path': str(OUT/'diag_v1_lowthr.log'), 'exit_path': str(OUT/'diag_v1_lowthr.exit'),
              'cache_path': str(CACHE), 'resume_command': './project/.venv/bin/python -u ./project/src/diag_exp003_50.py --limit 50 --budget-seconds 0',
              'prior_inference_seconds_50': 2267.64073263295,
              'prior_wall_seconds_50': 2755.161513486877, 'run_started_unix': time.time(),
              'previous_run_seconds': previous.get('run_wall_seconds'),
              'small_sample_validation': previous.get('small_sample_validation')}
    records = []
    for row in rows:
        path = CACHE/row['id']/'record.json'
        if path.exists():
            record = json.loads(path.read_text())
            assert record['id'] == row['id'] and record['configuration'] == config
            assert (path.parent/'probability.npy').is_file()
            records.append(record)
    if records:
        assert [r['id'] for r in records] == ids[:len(records)], 'cached wells must form cohort prefix'
    publish(report, records, 'loading_model')
    model_started = time.perf_counter()
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    model_config = checkpoint['model_config']
    assert model_config['encoder_name'] == 'tu-convnext_small'
    assert model_config['in_channels'] == 4 and model_config['classes'] == 7
    model = Unet(encoder_name='tu-convnext_small', encoder_weights=None, in_channels=4, classes=7)
    model.load_state_dict(checkpoint['model'], strict=True)
    report['checkpoint_epoch'] = checkpoint['epoch']
    report['checkpoint_model_config'] = model_config
    del checkpoint
    model.to(device='cuda', memory_format=torch.channels_last).eval()
    report['model_load_seconds'] = time.perf_counter()-model_started
    event('model_loaded', seconds=report['model_load_seconds'], epoch=report['checkpoint_epoch'], total_tiles=report['total_tiles'])
    try:
        for index, row in enumerate(rows):
            wid = row['id']
            folder = CACHE/wid
            folder.mkdir(parents=True, exist_ok=True)
            existing = next((r for r in records if r['id'] == wid), None)
            if existing and len(existing.get('thresholds',{})) == 4:
                event('cached_well', id=wid, completed=index+1, total=50)
                continue
            well_start = time.perf_counter()
            read_start = time.perf_counter()
            with Image.open(RAW/'train_images_b12'/f'{wid}.tif') as source:
                size = source.size
                image = np.asarray(source.convert('RGB'))
            read_seconds = time.perf_counter()-read_start
            if existing:
                record = existing
                probability = np.load(folder/'probability.npy', mmap_mode='r')
            else:
                validation = validate_coordinates(row, size)
                probability, inference = infer(model, image, row)
                atomic_array(folder/'probability.npy', probability)
                mask, counts = centerline_mask(row, probability.shape)
                atomic_array(folder/'gt_centerline_packed.npy', np.packbits(mask, axis=1))
                del mask
                record = {'id': wid, 'configuration': config, 'inference': inference,
                          'image_read_seconds': read_seconds, 'coordinate_validation': validation,
                          'gt_sampling': counts, 'thresholds': {}}
                high_histograms(record)
                record['probability_distributions'] = exact_distributions([record])
                atomic_json(folder/'record.json', record)
                records.append(record)
            if index == 0 and not report['small_sample_validation']:
                report['small_sample_validation'] = small_sample_validation(row, probability, image)
                event('small_sample_validated', **report['small_sample_validation'])
            zone = v1.zone_mask(row, (0,0), probability.shape)
            for threshold in THRESHOLDS:
                key = f'{threshold:.2f}'
                if key in record['thresholds']:
                    continue
                tick = time.perf_counter()
                segments = v1.v1_segments(probability, zone, image, threshold, 0, 0)
                curves = v1.link_v1(segments)
                post_seconds = time.perf_counter()-tick
                atomic_json(folder/f'curves_thr_{key}.json', {'id': wid, 'threshold': threshold, 'origin': [0,0], 'curves': curves})
                score = official_score(row, curves)
                score.update({'threshold': threshold, 'postprocess_seconds': post_seconds,
                              'predicted_curves': len(curves), 'segments': len(segments)})
                record['thresholds'][key] = score
                record['well_processing_seconds'] = record.get('well_processing_seconds',0) + time.perf_counter()-well_start
                well_start = time.perf_counter()
                atomic_json(folder/'record.json', record)
                event('threshold_scored', id=wid, completed_well_index=index+1, total=50, **score)
                del segments, curves
            del image, probability, zone
            publish(report, records, 'running')
            if index == 0:
                first = record['inference']
                projected_inference = first['inference_seconds']*report['total_tiles']/first['tiles']
                first_post = sum(v['postprocess_seconds']+v['scoring_seconds'] for v in record['thresholds'].values())
                projected_post = first_post*sum(s['width']*s['height'] for s in shapes)/(size[0]*size[1])
                projected = report['model_load_seconds'] + projected_inference + projected_post
                report['first_well_benchmark'] = {'id': wid, **first, 'well_processing_seconds': record['well_processing_seconds'],
                    'projected_50_inference_seconds_tile_scaled': projected_inference,
                    'projected_50_postprocess_scoring_seconds_pixel_scaled': projected_post,
                    'projected_50_seconds_excluding_disk_statistics': projected,
                    'estimated_speedup_vs_prior_inference': 2267.64073263295/projected_inference,
                    'estimate_basis': 'First well full-image tile throughput and first-well postprocess pixel throughput; disk, exact distribution scans, image variability and warmup may change total.'}
                event('first_well_benchmark', **report['first_well_benchmark'])
                if args.budget_seconds and projected > args.budget_seconds:
                    report['stop_reason'] = 'First-well measured rate projects full 50 beyond requested 2-3 minute target; saved first-well probability, GT union, four predictions and official scores for resume.'
                    report['expected_exit_code'] = 3
                    publish(report, records, 'paused_after_first_well_benchmark', distributions=True)
                    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
                    return 3
            if args.budget_seconds and time.perf_counter()-START > args.budget_seconds and len(records) < 50:
                report['stop_reason'] = 'Run budget reached at a completed-well boundary.'
                report['expected_exit_code'] = 3
                publish(report, records, 'paused_at_well_boundary', distributions=True)
                print(json.dumps(report, indent=2, allow_nan=False), flush=True)
                return 3
        report['expected_exit_code'] = 0
        publish(report, records, 'complete', distributions=True)
        assert report['complete'] and report['completed_wells'] == 50
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
        return 0
    except BaseException:
        report['error'] = traceback.format_exc()
        report['expected_exit_code'] = 1
        publish(report, records, 'failed')
        raise


if __name__ == '__main__':
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from segmentation_models_pytorch import Unet
    sys.path.insert(0, './project/src')
    sys.path.insert(0, str(RAW))
    import metric
    import eval_b12_v2 as v1
    import eval_b12_multitask as mt
    Image.MAX_IMAGE_PIXELS = None
    infer = torch.inference_mode()(infer)
    raise SystemExit(main())
