#!/usr/bin/env python3
"""Diagnose cached exp002 output and sample the original instance masks."""
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

RAW = Path('./workspace/data')
EXP = Path('./workspace/work/exp002_multibatch')
EVAL = EXP / 'eval_b12_v2'
PROBS = EVAL / 'probability_cache'
OUT = EXP / 'failure_diagnosis.json'
WORST = ('f0ff31f5', 'f0658fff', 'f17fc553', 'f0c3fadf', 'f18a1c4c')
LENGTH_BINS = ('length_50_to_lt100', 'length_100_to_250', 'length_gt250')
FP_KEYS = (*LENGTH_BINS, 'boundary_touch', 'boundary_majority', 'horizontal',
           'achromatic', 'color', 'local_gt_below_f_threshold', 'fragment_proxy',
           'pairable_but_unassigned')
MISS_KEYS = ('recall_lt_0_2', 'covered_best_f_lt_0_5', 'pairable_but_unassigned',
             'recall_0_2_to_lt0_5', 'recall_0_5_to_lt0_8', 'recall_ge_0_8')

csv.field_size_limit(sys.maxsize)
Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, str(RAW))
import metric


def read_rows(batch, wanted=None):
    with (RAW / f'train_curves_{batch}.csv').open(newline='') as handle:
        rows = csv.DictReader(handle)
        if wanted is None:
            return list(rows)
        result = []
        for row in rows:
            if row['id'] in wanted:
                result.append(row)
                if len(result) == len(wanted):
                    break
        return sorted(result, key=lambda row: row['id'])


def summarize(counts, keys):
    total = counts['total']
    return {'total': total, **{k: {'count': counts[k], 'fraction': counts[k] / total
                                  if total else None} for k in keys}}


def sample_xy(points, limit=None):
    if limit and len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    return np.rint(points).astype(np.int32)


def measure_fp(pred, zone, image_pixels, image_size, achromatic, best_f, prec, rec):
    points = pred.pts
    x, y = points.T
    boundary = np.zeros(len(points), dtype=bool)
    for x0, y0, x1, y1 in zone:
        boundary |= ((y >= y0) & (y <= y1)
                     & (np.minimum(abs(x - x0), abs(x - x1)) <= 6))
    if not achromatic:
        w, h = image_size
        xy = sample_xy(points, 512)
        rgb = np.asarray([image_pixels[int(col), int(row)][:3] for col, row in xy
                          if 0 <= col < w and 0 <= row < h])
        if not len(rgb):
            raise ValueError('No prediction sample within source image')
        achromatic = np.ptp(np.median(rgb, axis=0)) <= 20
    tags = ['achromatic' if achromatic else 'color']
    length = len(points) * metric.STEP
    tags.append(LENGTH_BINS[0 if length < 100 else 1 if length <= 250 else 2])
    if boundary.any():
        tags.append('boundary_touch')
    if boundary.mean() >= 0.5:
        tags.append('boundary_majority')
    if np.ptp(y) <= 12 and np.ptp(x) >= 30:
        tags.append('horizontal')
    if best_f >= metric.PAIR_F_MIN:
        tags.append('pairable_but_unassigned')
    elif np.any(prec > 0):
        tags.append('local_gt_below_f_threshold')
        if np.any((prec >= 0.5) & (prec > rec)):
            tags.append('fragment_proxy')
    return tags


def compare_window(gt, pred):
    shape = (len(pred), len(gt))
    precision, recall = np.zeros(shape), np.zeros(shape)
    union = [np.zeros(len(g.pts), dtype=bool) for g in gt]
    if pred:
        pb, gb = np.array([p.bbox for p in pred]), np.array([g.bbox for g in gt])
        distance = metric.TAU + 1e-9
        near = ((pb[:, None, 0] <= gb[:, 2] + distance)
                & (pb[:, None, 2] >= gb[:, 0] - distance)
                & (pb[:, None, 1] <= gb[:, 3] + distance)
                & (pb[:, None, 3] >= gb[:, 1] - distance))
        for pi, gi in zip(*np.nonzero(near)):
            p, g = pred[pi], gt[gi]
            hit_p = np.isfinite(g.tree.query(p.pts, distance_upper_bound=distance)[0])
            if hit_p.any():
                hit_g = np.isfinite(p.tree.query(g.pts, distance_upper_bound=distance)[0])
                precision[pi, gi], recall[pi, gi] = hit_p.mean(), hit_g.mean()
                union[gi] |= hit_g
    denominator = precision + recall
    f = np.divide(2 * precision * recall, denominator, out=np.zeros(shape), where=denominator > 0)
    ri, ci = linear_sum_assignment(-np.where(f >= metric.PAIR_F_MIN, f, 0))
    matched = f[ri, ci] >= metric.PAIR_F_MIN
    return f, precision, recall, union, set(ri[matched]), set(ci[matched])


def diagnose_well(args):
    row, cache, use_prob = args
    wid = row['id']
    record = json.loads((cache / f'{wid}.json').read_text())
    if record['id'] != wid or record.get('error'):
        raise ValueError(f'Invalid cached prediction for {wid}')
    zone = metric._parse_zone(row['zone'])
    gt = metric._Parts(metric._parse_curves(row['curves'], ValueError, wid))
    pred = metric._Parts(metric._parse_curves(record['curves'], ValueError, wid))
    prob = None
    if use_prob:
        prob_path = PROBS / f'{wid}.npy'
        origin = np.array(json.loads(prob_path.with_suffix('.json').read_text())['origin'])
        prob = np.load(prob_path, mmap_mode='r')
    fp, misses, probability = Counter(), Counter(), Counter()
    windows = pairs = 0
    with Image.open(RAW / 'train_images_b12' / f'{wid}.tif') as image:
        if image.mode not in ('1', 'L', 'I', 'RGB', 'RGBA'):
            image = image.convert('RGB')
        mono = image.mode in ('1', 'L', 'I')
        pixels = None
        first = math.floor(zone[:, 1].min() / metric.WINDOW) * metric.WINDOW
        for top in range(first, math.ceil(zone[:, 3].max()), metric.WINDOW):
            z = zone.copy()
            z[:, 1] = np.maximum(z[:, 1], top)
            z[:, 3] = np.minimum(z[:, 3], top + metric.WINDOW)
            z = z[z[:, 3] > z[:, 1]]
            if not len(z) or not (g := gt.window(z)):
                continue
            p = pred.window(z)
            f, precision, recall, union, matched_p, matched_g = compare_window(g, p)
            windows += 1
            pairs += len(matched_g)
            for i, curve in enumerate(p):
                if i in matched_p:
                    continue
                if pixels is None and not mono:
                    pixels = image.load()
                fp['total'] += 1
                fp.update(measure_fp(curve, z, pixels, image.size, mono,
                                     f[i].max(initial=0), precision[i], recall[i]))
            for j, curve in enumerate(g):
                if j in matched_g:
                    continue
                coverage, best_f = union[j].mean(), f[:, j].max(initial=0)
                misses['total'] += 1
                if coverage < 0.2:
                    misses['recall_lt_0_2'] += 1
                    category = 'recall_lt_0_2'
                else:
                    category = ('covered_best_f_lt_0_5' if best_f < metric.PAIR_F_MIN
                                else 'pairable_but_unassigned')
                    misses[category] += 1
                    bin_name = 'recall_0_2_to_lt0_5' if coverage < 0.5 else (
                        'recall_0_5_to_lt0_8' if coverage < 0.8 else 'recall_ge_0_8')
                    misses[bin_name] += 1
                if prob is not None:
                    x, y = (sample_xy(curve.pts, limit=128) - origin).T
                    valid = (x >= 0) & (x < prob.shape[1]) & (y >= 0) & (y < prob.shape[0])
                    values = prob[y[valid], x[valid]]
                    probability['points'] += len(values)
                    probability['windows'] += bool(len(values))
                    probability['below_0_60_points'] += int((values < 0.6).sum())
                    probability[f'{category}_points'] += len(values)
                    probability[f'{category}_below_0_60_points'] += int((values < 0.6).sum())
    return wid, windows, pairs, fp, misses, probability


def inspect_masks(batch):
    folder = RAW / f'train_masks_{batch}'
    candidates = {p.stem for p in sorted(folder.glob('*.png'))[:2]}
    rows = read_rows(batch, candidates)
    if len(rows) != 2:
        raise ValueError(f'{batch}: expected two mask IDs with corresponding CSV records')
    results = []
    for row in rows:
        wid = row['id']
        curves = metric._parse_curves(row['curves'], ValueError, wid)
        with Image.open(folder / f'{wid}.png') as image:
            if image.mode not in ('L', 'P'):
                raise ValueError(f'{wid}: unsupported mask mode {image.mode}')
            width, height = image.size
            histogram = image.histogram()
            pixels = image.load()
            ids = [i for i, count in enumerate(histogram) if i and count]
            positions, memberships, details = [], [], []
            for i, parts in enumerate(curves, 1):
                xy = sample_xy(metric._sample_curve(parts)[0])
                x, y = xy.T
                valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
                flat = np.unique(y[valid] * width + x[valid])
                positions.append(flat)
                memberships.append(np.full(len(flat), i, dtype=np.int32))
            flat, reverse, multiplicity = np.unique(np.concatenate(positions),
                return_inverse=True, return_counts=True)
            values = np.fromiter((pixels[int(k % width), int(k // width)] for k in flat),
                                 dtype=np.uint8, count=len(flat))
            first = np.full(len(flat), len(curves) + 1, dtype=np.int32)
            last = np.zeros(len(flat), dtype=np.int32)
            members = np.concatenate(memberships)
            np.minimum.at(first, reverse, members)
            np.maximum.at(last, reverse, members)
            shared = multiplicity >= 2
            overlap_is_member = np.zeros(len(flat), dtype=bool)
            np.logical_or.at(overlap_is_member, reverse, values[reverse] == members)
            for i in range(1, len(curves) + 1):
                outside_overlap = (members == i) & ~shared[reverse]
                labels = values[reverse[outside_overlap]]
                counts = np.bincount(labels, minlength=256)
                covered = counts[1:].sum()
                dominant = int(counts[1:].argmax() + 1) if covered else 0
                details.append({'curve_csv_index_1based': i, 'unique_nonshared_center_pixels': len(labels),
                    'dominant_nonzero_value': dominant, 'csv_id_pixels': int(counts[i]) if i < 256 else 0,
                    'background_pixels': int(counts[0]),
                    'other_id_pixels': int(covered - (counts[i] if i < 256 else 0))})
            results.append({'batch': batch, 'id': wid, 'mode': image.mode, 'csv_curves': len(curves),
                'mask_ids': ids, 'id_set_matches_csv': ids == list(range(1, len(curves) + 1)),
                'dominant_ids_match_csv': all(x['dominant_nonzero_value'] == x['curve_csv_index_1based']
                                              for x in details),
                'curves': details, 'shared_center_pixels': int(shared.sum()),
                'shared_first_csv_id': int((shared & (values == first)).sum()),
                'shared_last_csv_id': int((shared & (values == last)).sum()),
                'shared_any_member_id': int((shared & overlap_is_member).sum()),
                'shared_background': int((shared & (values == 0)).sum())})
    return results


def main():
    started = time.monotonic()
    rows = sorted(read_rows('b12'), key=lambda row: row['id'])[:50]
    cache = EVAL / 'isolation_50/v1_thr_0.60'
    assert len(rows) == 50 and all((cache / f"{row['id']}.json").is_file() for row in rows)
    probability_ids = [rows[i]['id'] for i in np.linspace(0, 49, 10, dtype=int)]
    args = [(row, cache, row['id'] in probability_ids) for row in rows]
    with ProcessPoolExecutor(max_workers=min(12, len(os.sched_getaffinity(0)))) as pool:
        tasks = [pool.submit(diagnose_well, arg) for arg in args]
        mask_tasks = [pool.submit(inspect_masks, f'b{i:02}') for i in range(1, 12)]
        wells = [task.result() for task in tasks]
        masks = [well for task in mask_tasks for well in task.result()]
    fp, misses, probability = Counter(), Counter(), Counter()
    worst = {}
    for wid, windows, pairs, well_fp, well_misses, well_prob in wells:
        fp.update(well_fp)
        misses.update(well_misses)
        probability.update(well_prob)
        if wid in WORST:
            worst[wid] = {'windows': windows, 'pairs': pairs, 'spurious': summarize(well_fp, FP_KEYS),
                          'missed': summarize(well_misses, MISS_KEYS)}
    assert len(worst) == len(WORST)
    report = {
        'prediction_cache': str(cache), 'b12_wells': len(wells),
        'scored_windows': sum(well[1] for well in wells), 'pairs': sum(well[2] for well in wells),
        'method': {'matching': 'Official 1600-row windows, 4px tolerance, Hungarian assignment with F >= 0.5',
            'boundary': 'Within 6px of a zone side at an in-range y, reported for any or >=50% of points',
            'length': 'Clipped 1px metric sample count as approximate arclength',
            'color': 'Median of up to 512 source RGB centerline samples, channel range <=20 is achromatic',
            'fp_fragment_proxy': 'Best F < 0.5 and a GT pair has precision >=0.5 and precision > recall',
            'missed_coverage': 'Fraction of GT points within 4px of the union of scored predictions in its window',
            'probability': 'Up to 128 nearest-pixel centerline samples per missed GT, cached maps, threshold 0.60',
            'mask': 'Two lexicographically first mask IDs per batch. Shared pixels use rounded 1px CSV samples.'},
        'spurious': summarize(fp, FP_KEYS), 'missed': summarize(misses, MISS_KEYS),
        'missed_probability': {'sampled_wells': probability_ids, **probability},
        'worst_five': worst,
        'mask_audit': {'wells': len(masks), 'csv_curves': sum(well['csv_curves'] for well in masks),
                       'wells_with_matching_id_set': sum(well['id_set_matches_csv'] for well in masks),
                       'wells_with_matching_dominant_ids': sum(well['dominant_ids_match_csv'] for well in masks),
                       **{key: sum(well[key] for well in masks) for key in (
                           'shared_center_pixels', 'shared_first_csv_id', 'shared_last_csv_id',
                           'shared_any_member_id', 'shared_background')}},
        'runtime_seconds': round(time.monotonic() - started, 3),
    }
    report['mask_audit']['details'] = masks
    temp = OUT.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n')
    temp.replace(OUT)
    del report['mask_audit']['details']
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
