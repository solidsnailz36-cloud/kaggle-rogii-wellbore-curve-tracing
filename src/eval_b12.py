#!/usr/bin/env python3
"""Evaluate b12 with overlapped BF16 inference and branch-split curve tracing."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage
from segmentation_models_pytorch import Unet
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

SEED = 42
RAW = Path('./workspace/data')
EXP = Path('./workspace/work/exp001_unet_r34')
OUTPUT = EXP / 'eval_b12'
TILE = 1024
STRIDE = 960
ROWS = 8192
HALO = 64
THRESHOLDS = [0.30, 0.40, 0.50]
Image.MAX_IMAGE_PIXELS = None
csv.field_size_limit(sys.maxsize)


@dataclass
class Segment:
    points: np.ndarray
    color: np.ndarray
    length: float


def curve_length(curve):
    total = 0.0
    previous = None
    for point in curve:
        if point is not None and previous is not None:
            total += float(np.hypot(point[0] - previous[0], point[1] - previous[1]))
        previous = point
    return total


def starts(length):
    if length <= TILE:
        return [0]
    positions = list(range(0, length - TILE + 1, STRIDE))
    if positions[-1] != length - TILE:
        positions.append(length - TILE)
    return positions


@torch.inference_mode()
def infer_window(model, rgb, device):
    height, width = rgb.shape[:2]
    total = np.zeros((height, width), np.float32)
    denominator = np.zeros_like(total)
    taper = np.maximum(np.hanning(TILE).astype(np.float32), 0.05)
    weight = taper[:, None] * taper[None, :]
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    positions = [(y, x) for y in starts(height) for x in starts(width)]
    for offset in range(0, len(positions), 4):
        coordinates = positions[offset:offset + 4]
        tiles = np.full((len(coordinates), TILE, TILE, 3), 255, np.uint8)
        for index, (y, x) in enumerate(coordinates):
            h, w = min(TILE, height - y), min(TILE, width - x)
            tiles[index, :h, :w] = rgb[y:y + h, x:x + w]
        tensor = torch.from_numpy(tiles.transpose(0, 3, 1, 2).copy()).to(device).float().div_(255)
        tensor = (tensor - mean) / std
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(tensor)
        probabilities = prediction.float().sigmoid()[:, 0].cpu().numpy()
        for index, (y, x) in enumerate(coordinates):
            h, w = min(TILE, height - y), min(TILE, width - x)
            total[y:y + h, x:x + w] += probabilities[index, :h, :w] * weight[:h, :w]
            denominator[y:y + h, x:x + w] += weight[:h, :w]
    return total / np.maximum(denominator, 1e-8)


def zone_mask(rectangles, width, y0, y1):
    zone = np.zeros((y1 - y0, width), bool)
    for x0, a, x1, b in rectangles:
        left, right = max(0, int(np.ceil(x0))), min(width, int(np.floor(x1)) + 1)
        top, bottom = max(y0, int(np.ceil(a))), min(y1, int(np.floor(b)) + 1)
        if right > left and bottom > top:
            zone[top - y0:bottom - y0, left:right] = True
    return zone


def order_component(coords):
    points = {(int(y), int(x)) for y, x in coords}
    def neighbors(point):
        y, x = point
        return [(y + dy, x + dx) for dy in [-1, 0, 1] for dx in [-1, 0, 1] if (dy or dx) and (y + dy, x + dx) in points]
    endpoints = [point for point in points if len(neighbors(point)) <= 1]
    current = min(endpoints) if endpoints else min(points)
    ordered = []
    while current in points:
        ordered.append(current)
        adjacent = neighbors(current)
        points.remove(current)
        if not adjacent:
            break
        current = min(adjacent)
    return np.asarray(ordered, np.int32)


def trace_segments(probability, zone, rgb, threshold, keep_top, keep_bottom, global_y):
    skeleton = skeletonize((probability >= threshold) & zone)
    degree = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - skeleton
    skeleton &= degree < 3
    skeleton[:keep_top] = False
    skeleton[keep_bottom:] = False
    labels, count = ndimage.label(skeleton, structure=np.ones((3, 3), np.uint8))
    segments = []
    for number, slices in enumerate(ndimage.find_objects(labels, max_label=count), 1):
        if slices is None:
            continue
        coordinates = np.argwhere(labels[slices] == number)
        if len(coordinates) < 2:
            continue
        coordinates[:, 0] += slices[0].start
        coordinates[:, 1] += slices[1].start
        ordered = order_component(coordinates)
        if len(ordered) < 2:
            continue
        sample = ordered[::max(1, len(ordered) // 64)]
        color = np.median(rgb[sample[:, 0], sample[:, 1]], axis=0).astype(np.float32)
        points = approximate_polygon(ordered[:, ::-1], tolerance=1.5)
        points = np.rint(points).astype(np.int32)
        if len(points) < 2:
            continue
        points[:, 1] += global_y
        if tuple(points[0, ::-1]) > tuple(points[-1, ::-1]):
            points = points[::-1].copy()
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if length > 0:
            segments.append(Segment(points, color, length))
    return segments


def link_segments(segments):
    if not segments:
        return []
    ordered = sorted(range(len(segments)), key=lambda index: int(segments[index].points[0, 1]))
    start_rows = np.array([segments[index].points[0, 1] for index in ordered])
    start_x = np.array([segments[index].points[0, 0] for index in ordered])
    candidates = []
    for source, segment in enumerate(segments):
        x, y = segment.points[-1]
        low, high = np.searchsorted(start_rows, [y, y + 40], side='right')
        positions = np.flatnonzero(np.abs(start_x[low:high] - x) <= 20) + low
        for position in positions:
            target = ordered[position]
            next_segment = segments[target]
            if target == source:
                continue
            color_distance = float(np.linalg.norm(segment.color - next_segment.color))
            if color_distance <= 45:
                dx, dy = next_segment.points[0] - segment.points[-1]
                cost = float(dy / 40 + abs(dx) / 20 + color_distance / 45)
                candidates.append((cost, source, target))
    successor, predecessor = {}, set()
    for _, source, target in sorted(candidates):
        if source not in successor and target not in predecessor:
            successor[source] = target
            predecessor.add(target)
    curves, visited = [], set()
    for start in ordered:
        if start in predecessor or start in visited:
            continue
        current, curve = start, []
        while current not in visited:
            visited.add(current)
            points = segments[current].points.tolist()
            if curve and np.linalg.norm(np.subtract(points[0], curve[-1])) > 8:
                curve.append(None)
            curve.extend(points)
            if current not in successor:
                break
            current = successor[current]
        length = curve_length(curve)
        if length >= 50:
            curves.append((length, curve))
    curves.sort(key=lambda item: item[0], reverse=True)
    return [curve for _, curve in curves[:300]]


def predict_well(model, well_id, thresholds, device):
    started = time.perf_counter()
    with Image.open(RAW / 'train_images_b12' / f'{well_id}.tif') as source:
        image = source.convert('RGB')
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    rectangles = json.loads(ROWS_BY_ID[well_id]['zone'])
    first = max(0, int(np.floor(min(rect[1] for rect in rectangles))))
    last = min(height, int(np.ceil(max(rect[3] for rect in rectangles))) + 1)
    segments = {threshold: [] for threshold in thresholds}
    inference_seconds = 0.0
    postprocess_seconds = dict.fromkeys(thresholds, 0.0)
    for top in range(first, last, ROWS):
        bottom = min(top + ROWS, last)
        read_top, read_bottom = max(0, top - HALO), min(height, bottom + HALO)
        window = rgb[read_top:read_bottom]
        valid = zone_mask(rectangles, width, read_top, read_bottom)
        if not valid.any():
            continue
        tick = time.perf_counter()
        probability = infer_window(model, window, device)
        inference_seconds += time.perf_counter() - tick
        for threshold in thresholds:
            tick = time.perf_counter()
            segments[threshold].extend(trace_segments(probability, valid, window, threshold, top - read_top, bottom - read_top, read_top))
            postprocess_seconds[threshold] += time.perf_counter() - tick
        del probability, valid
    predictions = {}
    for threshold in thresholds:
        tick = time.perf_counter()
        predictions[threshold] = link_segments(segments[threshold])
        postprocess_seconds[threshold] += time.perf_counter() - tick
    image.close()
    del rgb, segments
    return predictions, {'elapsed_seconds': time.perf_counter() - started, 'inference_seconds': inference_seconds, 'postprocess_seconds': {str(key): value for key, value in postprocess_seconds.items()}}


def read_rows():
    with (RAW / 'train_curves_b12.csv').open(newline='') as handle:
        return list(csv.DictReader(handle))


def score_predictions(rows, records, details=False):
    sys.path.insert(0, str(RAW))
    import metric
    ids = {record['id'] for record in records}
    solution = pd.DataFrame([row for row in rows if row['id'] in ids])
    submission = pd.DataFrame([{'id': record['id'], 'curves': json.dumps(record['curves'], separators=(',', ':'))} for record in records])
    score = metric.score(solution, submission, 'id', n_jobs=1)
    if not details:
        return score, None, None
    totals = {'windows': 0, 'pairs': 0.0, 'missed': 0.0, 'spurious': 0.0, 'sum_f': 0.0}
    original = metric._summarize
    def collect(results, weights, want_details, weighted):
        for value, pairs, missed, spurious in results:
            totals['windows'] += 1
            totals['pairs'] += pairs
            totals['missed'] += missed
            totals['spurious'] += spurious
            totals['sum_f'] += value * (pairs + 0.5 * missed + 0.5 * spurious)
        return original(results, weights, want_details, weighted)
    metric._summarize = collect
    try:
        well_details = metric.score_per_well(solution, submission, 'id', details=True, n_jobs=1)
    finally:
        metric._summarize = original
    summary = {f'mean_{key}_per_window': totals[key] / max(1, totals['windows']) for key in ['pairs', 'missed', 'spurious']}
    summary['matched_pair_mean_f'] = totals['sum_f'] / max(1, totals['pairs'])
    summary['windows'] = totals['windows']
    for index, key in enumerate(['pairs', 'missed', 'spurious'], 1):
        summary[f'mean_window_{key}_averaged_over_wells'] = float(np.mean([value[index] for value in well_details.values() if value is not None]))
    return score, well_details, summary


def cache_path(threshold, well_id):
    return OUTPUT / f'thr_{threshold:.2f}' / f'{well_id}.json'


def evaluate_ids(model, ids, thresholds, device):
    for index, well_id in enumerate(ids, 1):
        if all(cache_path(threshold, well_id).is_file() for threshold in thresholds):
            continue
        try:
            predictions, timings = predict_well(model, well_id, thresholds, device)
            error = None
        except Exception:
            error = traceback.format_exc()
            print(f'WARNING well={well_id}\n{error}', flush=True)
            predictions = dict.fromkeys(thresholds, [])
            timings = {'elapsed_seconds': 0.0, 'inference_seconds': 0.0, 'postprocess_seconds': {str(threshold): 0.0 for threshold in thresholds}}
            torch.cuda.empty_cache()
        for threshold in thresholds:
            path = cache_path(threshold, well_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {'id': well_id, 'threshold': threshold, 'curves': predictions[threshold], 'timings': timings, 'error': error}
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(record, separators=(',', ':')))
            temporary.replace(path)
        print(f'wells={index}/{len(ids)} id={well_id} seconds={timings["elapsed_seconds"]:.2f} curves=' + str({str(t): len(predictions[t]) for t in thresholds}), flush=True)


def get_records(ids, threshold):
    return [json.loads(cache_path(threshold, well_id).read_text()) for well_id in ids]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--scan-only', action='store_true')
    args = parser.parse_args()
    if os.uname().nodename != 'gongweilinux' or os.system('mountpoint -q ./workspace'):
        raise RuntimeError('wrong host or unmounted data disk')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    global ROWS_BY_ID
    rows = read_rows()
    ROWS_BY_ID = {row['id']: row for row in rows}
    ids = sorted(ROWS_BY_ID)
    missing = [well_id for well_id in ids if not (RAW / 'train_images_b12' / f'{well_id}.tif').is_file()]
    if missing:
        raise RuntimeError(f'missing b12 TIFFs: {missing[:5]} count={len(missing)}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(EXP / 'best.pt', map_location='cpu', weights_only=False)
    model = Unet(encoder_name='resnet34', encoder_weights=None, in_channels=3, classes=1)
    model.load_state_dict(checkpoint['model'])
    device = torch.device('cuda')
    model.to(device).eval()
    epoch = checkpoint['epoch']
    del checkpoint
    meta_path = OUTPUT / 'evaluation_config.json'
    config = {'seed': SEED, 'checkpoint_epoch': epoch, 'tile': TILE, 'stride': STRIDE, 'row_chunk': ROWS, 'thresholds': THRESHOLDS, 'data_root': str(RAW)}
    if meta_path.exists() and json.loads(meta_path.read_text()) != config:
        raise ValueError('evaluation cache configuration differs from current model/configuration')
    meta_path.write_text(json.dumps(config, indent=2))
    print(f'loaded best.pt epoch={epoch} b12 wells={len(ids)}', flush=True)
    scan_ids = ids[:min(50, args.limit)] if args.limit else ids[:50]
    evaluate_ids(model, scan_ids, THRESHOLDS, device)
    scan = []
    for threshold in THRESHOLDS:
        records = get_records(scan_ids, threshold)
        value, _, _ = score_predictions(rows, records)
        scan.append({'threshold': threshold, 'curve_pq': value, 'wells': len(records)})
        print(f'threshold={threshold:.2f} curve_pq={value:.8f}', flush=True)
    pd.DataFrame(scan).to_csv(OUTPUT / 'threshold_scan.csv', index=False)
    best_threshold = max(scan, key=lambda value: value['curve_pq'])['threshold']
    if args.scan_only:
        return
    selected_ids = ids[:args.limit] if args.limit else ids
    evaluate_ids(model, selected_ids, [best_threshold], device)
    records = get_records(selected_ids, best_threshold)
    value, details, summary = score_predictions(rows, records, details=True)
    per_well = []
    for record in records:
        detail = details[record['id']]
        if detail is None:
            continue
        score, pairs, missed, spurious = map(float, detail)
        reason = 'missed curves dominate' if missed > 1.5 * spurious else 'unmatched predictions dominate' if spurious > 1.5 * missed else 'missed curves and unmatched predictions both contribute'
        timing = record['timings']
        seconds = timing['inference_seconds'] + timing['postprocess_seconds'][str(best_threshold)]
        per_well.append({'id': record['id'], 'score': score, 'pairs': pairs, 'missed': missed, 'spurious': spurious, 'predicted_curves': len(record['curves']), 'seconds': seconds, 'reason': reason})
    pd.DataFrame(per_well).to_csv(OUTPUT / 'per_well.csv', index=False)
    submission = pd.DataFrame([{'id': record['id'], 'curves': json.dumps(record['curves'], separators=(',', ':'))} for record in records])
    submission.to_csv(OUTPUT / 'b12_predictions.csv', index=False)
    scores = [record['score'] for record in per_well]
    report = {'seed': SEED, 'checkpoint_epoch': epoch, 'threshold_scan': scan, 'threshold': best_threshold, 'wells': len(records), 'curve_pq': value, 'median': float(np.median(scores)), 'p10': float(np.percentile(scores, 10)), 'p90': float(np.percentile(scores, 90)), 'mean_inference_postprocess_seconds': float(np.mean([row['seconds'] for row in per_well])), **summary, 'worst_five': sorted(per_well, key=lambda row: row['score'])[:5], 'failed_wells': [{'id': row['id'], 'error': row['error']} for row in records if row['error']], 'peak_vram_gib': torch.cuda.max_memory_allocated() / 1024**3}
    (OUTPUT / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if report['failed_wells']:
        raise RuntimeError('some wells failed and were written as [], see report')


if __name__ == '__main__':
    main()
