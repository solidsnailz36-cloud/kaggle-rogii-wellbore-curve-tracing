#!/usr/bin/env python3
"""Cache exp003 multitask fields and evaluate orientation/embedding guided linking."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from segmentation_models_pytorch import Unet
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

ROOT = Path('./workspace')
RAW = ROOT / 'data'
EXP = ROOT / 'work/exp003_multitask'
OUT = EXP / 'eval_50'
CACHE = OUT / 'mt_cache'
REPORT = OUT / 'trace_mt_50.json'
LOG = OUT / 'trace_mt_50.log'
EXIT = OUT / 'trace_mt_50.exit'
CHECKPOINT = EXP / 'best.pt'
TILE, STRIDE, BATCH = 768, 576, 8
THRESHOLD = 0.25
GAPS = (60, 120)
EMBEDDING_LIMITS = (0.8, 1.5, 999.0)
MAX_CURVES = 300
SEED = 503
LINK_VERSION = 'orientation_candidate_chord_v2'
EXPECTED_IDS = (
    'f0341602', 'f0380104', 'f03a9c39', 'f0458a46', 'f04c9484',
    'f05006c6', 'f06260f9', 'f0658fff', 'f07c1a02', 'f07f1c03',
    'f08db1c4', 'f0b46671', 'f0c0bbef', 'f0c3fadf', 'f0cabf86',
    'f0dcd3eb', 'f0ea226b', 'f0eadf41', 'f0f9f86f',
    'f0fcb077', 'f0ff31f5', 'f107033c', 'f10b0232', 'f12944ac',
    'f12f4f22', 'f13b90d0', 'f146524d', 'f1476066', 'f16a0f5c',
    'f17006da', 'f1769f4a', 'f17fc553', 'f1814437', 'f182713b',
    'f182da6e', 'f186d295', 'f18a1c4c', 'f1bc2c1e', 'f1deb901',
    'f1e0f911', 'f1e2331f', 'f1e5ec36', 'f1ee2331', 'f2091ad8',
    'f21405a0', 'f214cd83', 'f216bb3c', 'f23737dd', 'f257c504', 'f2611dd4',
)

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(RAW))
import metric

Image.MAX_IMAGE_PIXELS = None
csv.field_size_limit(sys.maxsize)


def event(name, **fields):
    print(json.dumps({'event': name, 'elapsed_seconds': time.perf_counter() - START, **fields}, allow_nan=False), flush=True)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_array(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        np.save(handle, value, allow_pickle=False)
    temporary.replace(path)


def load_rows(limit):
    if not 1 <= limit <= 50:
        raise ValueError('--limit must be between 1 and 50')
    with (RAW / 'train_curves_b12.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: row['id'])
    rows = rows[:limit]
    if len(rows) != limit:
        raise RuntimeError(f'b12 CSV has {len(rows)} rows, requested {limit}')
    if limit == 50 and tuple(row['id'] for row in rows) != EXPECTED_IDS:
        raise RuntimeError('sorted first 50 b12 IDs differ from the validated ID list')
    if len({row['id'] for row in rows}) != limit:
        raise RuntimeError('selected b12 IDs are not unique')
    return rows


def zone_roi(zone, size):
    width, height = size
    x0 = max(0, int(math.ceil(min(rect[0] for rect in zone))))
    y0 = max(0, int(math.ceil(min(rect[1] for rect in zone))))
    x1 = min(width, int(math.floor(max(rect[2] for rect in zone))) + 1)
    y1 = min(height, int(math.floor(max(rect[3] for rect in zone))) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('zone bounding box is empty')
    return x0, y0, x1, y1


def starts(length):
    if length <= TILE:
        return [0]
    positions = list(range(0, length - TILE + 1, STRIDE))
    if positions[-1] != length - TILE:
        positions.append(length - TILE)
    return positions


def zone_mask(zone, origin, shape):
    x0, y0 = origin
    height, width = shape
    out = np.zeros(shape, bool)
    for left, top, right, bottom in zone:
        xa = max(x0, int(math.ceil(left)))
        xb = min(x0 + width, int(math.floor(right)) + 1)
        ya = max(y0, int(math.ceil(top)))
        yb = min(y0 + height, int(math.floor(bottom)) + 1)
        if xa < xb and ya < yb:
            out[ya-y0:yb-y0, xa-x0:xb-x0] = True
    return out


def track_tile(zone, x, y, height, width):
    field = np.zeros((height, width), np.float32)
    for left, top, right, bottom in zone:
        xa = max(x, int(math.ceil(left)))
        xb = min(x + width, int(math.floor(right)) + 1)
        ya = max(y, int(math.ceil(top)))
        yb = min(y + height, int(math.floor(bottom)) + 1)
        if xa < xb and ya < yb:
            field[ya-y:yb-y, xa-x:xb-x] = np.clip(
                (np.arange(xa, xb) - left) / max(right - left, 1.0), 0, 1
            )[None, :]
    return field


@torch.inference_mode()
def infer(model, row):
    zone = metric._parse_zone(row['zone'])
    image_path = RAW / 'train_images_b12' / f"{row['id']}.tif"
    with Image.open(image_path) as image_file:
        image_file.load()
        full_shape = [image_file.height, image_file.width]
        x0, y0, x1, y1 = zone_roi(zone, image_file.size)
        image = np.asarray(image_file.crop((x0, y0, x1, y1)).convert('RGB'))
    height, width = image.shape[:2]
    positions = [(y, x) for y in starts(height) for x in starts(width)]
    sums = np.zeros((7, height, width), np.float32)
    counts = np.zeros((height, width), np.float32)
    mean = np.asarray([.485, .456, .406], np.float32)[:, None, None]
    std = np.asarray([.229, .224, .225], np.float32)[:, None, None]
    model.eval()
    began = time.perf_counter()
    for offset in range(0, len(positions), BATCH):
        current = positions[offset:offset+BATCH]
        tiles = np.full((len(current), TILE, TILE, 3), 255, np.uint8)
        tracks = np.zeros((len(current), TILE, TILE), np.float32)
        for index, (y, x) in enumerate(current):
            tile_h, tile_w = min(TILE, height-y), min(TILE, width-x)
            tiles[index, :tile_h, :tile_w] = image[y:y+tile_h, x:x+tile_w]
            tracks[index, :tile_h, :tile_w] = track_tile(zone, x+x0, y+y0, tile_h, tile_w)
        rgb = tiles.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        rgb = (rgb - mean[None]) / std[None]
        inputs = np.concatenate((rgb, tracks[:, None]), axis=1)
        tensor = torch.from_numpy(np.ascontiguousarray(inputs)).to('cuda', memory_format=torch.channels_last)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            output = model(tensor)
        if offset == 0:
            if output.shape != (len(current), 7, TILE, TILE):
                raise RuntimeError(f'unexpected model output {tuple(output.shape)}')
            if not torch.isfinite(output).all() or model.training:
                raise RuntimeError('model output contains invalid values or model is not in eval mode')
        values = output.float().cpu().numpy()
        values[:, 0] = 1.0 / (1.0 + np.exp(-np.clip(values[:, 0], -20, 20)))
        for index, (y, x) in enumerate(current):
            tile_h, tile_w = min(TILE, height-y), min(TILE, width-x)
            sums[:, y:y+tile_h, x:x+tile_w] += values[index, :, :tile_h, :tile_w]
            counts[y:y+tile_h, x:x+tile_w] += 1
        event('inference_tiles', id=row['id'], done=min(offset+BATCH, len(positions)), total=len(positions))
    if not np.all(counts > 0):
        raise RuntimeError('sliding windows left uncached pixels')
    sums /= counts[None]
    if not np.isfinite(sums).all() or sums[0].min() < 0 or sums[0].max() > 1:
        raise RuntimeError('invalid blended fields')
    return sums.astype(np.float16), (x0, y0), {
        'inference_seconds': time.perf_counter() - began,
        'tiles': len(positions),
        'roi_shape': [height, width],
        'full_image_shape': full_shape,
        'overlap_aggregation': 'uniform mean',
    }


def cache_folder(wid):
    return CACHE / wid


def save_cache(wid, fields, origin, row, timing, checkpoint_meta):
    folder = cache_folder(wid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'metadata.json').unlink(missing_ok=True)
    arrays = {
        'probability.npy': fields[0],
        'orientation.npy': fields[1:3],
        'embedding.npy': fields[3:7],
    }
    for name, array in arrays.items():
        if array.dtype != np.float16:
            raise RuntimeError(f'{wid} {name} must be float16')
        atomic_array(folder / name, array)
    metadata = {
        'id': wid, 'origin': list(origin), 'shape': list(fields.shape[1:]),
        'dtype': 'float16', 'channels': {'probability': [0], 'orientation': [1, 2], 'embedding': [3, 4, 5, 6]},
        'tile': TILE, 'stride': STRIDE, 'batch': BATCH, 'precision': 'bfloat16',
        'checkpoint': checkpoint_meta, 'zone': json.loads(row['zone']), 'timing': timing,
    }
    atomic_json(folder / 'metadata.json', metadata)


def load_cache(wid, row, checkpoint_meta):
    folder = cache_folder(wid)
    metadata_path = folder / 'metadata.json'
    if not metadata_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text())
        if (metadata['id'] != wid or metadata['dtype'] != 'float16' or metadata['tile'] != TILE
                or metadata['stride'] != STRIDE or metadata['batch'] != BATCH
                or metadata['precision'] != 'bfloat16' or metadata['checkpoint'] != checkpoint_meta
                or metadata['zone'] != json.loads(row['zone'])):
            return None
        shape = tuple(metadata['shape'])
        arrays = [np.load(folder / name, mmap_mode='r', allow_pickle=False) for name in
                  ('probability.npy', 'orientation.npy', 'embedding.npy')]
        expected = [(shape[0], shape[1]), (2, shape[0], shape[1]), (4, shape[0], shape[1])]
        if any(array.shape != wanted or array.dtype != np.float16 for array, wanted in zip(arrays, expected)):
            return None
        if not all(np.isfinite(array).all() for array in arrays):
            return None
        fields = np.concatenate([arrays[0][None], arrays[1], arrays[2]], axis=0)
        return fields, tuple(metadata['origin']), metadata['timing']
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def order_component(coords):
    remaining = {(int(y), int(x)) for y, x in coords}
    if not remaining:
        return np.zeros((0, 2), np.int32)

    def adjacent(point):
        y, x = point
        return [(y+dy, x+dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                if (dy or dx) and (y+dy, x+dx) in remaining]

    ends = [point for point in remaining if len(adjacent(point)) <= 1]
    current = min(ends) if ends else min(remaining)
    ordered = []
    previous = None
    while current in remaining:
        ordered.append(current)
        remaining.remove(current)
        choices = [point for point in adjacent(current) if point != previous]
        if not choices:
            if not remaining:
                break
            current = min(remaining)
            previous = None
            continue
        if len(choices) > 1 and previous is not None:
            incoming = np.asarray(current) - np.asarray(previous)
            choices.sort(key=lambda point: -float(np.dot(incoming, np.asarray(point)-np.asarray(current))))
        previous, current = current, choices[0]
    return np.asarray(ordered, np.int32)


class Segment:
    def __init__(self, points, color, origin):
        self.points = np.asarray(points, np.int32)
        self.color = np.asarray(color, np.float32)
        self.length = float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum()) if len(self.points) > 1 else 0.0
        self.origin = origin


def v1_segments(probability, zone, rgb, threshold, origin):
    skel = skeletonize((probability >= threshold) & zone)
    degree = ndimage.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - skel
    skel &= degree < 3
    labels, count = ndimage.label(skel, structure=np.ones((3, 3), np.uint8))
    segments = []
    for index, box in enumerate(ndimage.find_objects(labels, max_label=count), 1):
        if box is None:
            continue
        coords = np.argwhere(labels[box] == index)
        if len(coords) < 2:
            continue
        coords[:, 0] += box[0].start
        coords[:, 1] += box[1].start
        ordered = order_component(coords)
        if len(ordered) < 2:
            continue
        sample = ordered[::max(1, len(ordered)//64)]
        color = np.median(rgb[sample[:, 0], sample[:, 1]], axis=0)
        points = np.rint(approximate_polygon(ordered[:, ::-1], tolerance=1.5)).astype(np.int32)
        if len(points) < 2:
            continue
        points[:, 0] += origin[0]
        points[:, 1] += origin[1]
        if tuple(points[0, ::-1]) > tuple(points[-1, ::-1]):
            points = points[::-1].copy()
        segment = Segment(points, color, origin)
        if segment.length:
            segments.append(segment)
    return segments


def curve_length(points):
    total = 0.0
    previous = None
    for point in points:
        if point is not None and previous is not None:
            total += float(np.hypot(point[0]-previous[0], point[1]-previous[1]))
        previous = point
    return total


def endpoint_field(field, points, at_start, origin):
    sample = points[:9] if at_start else points[-9:]
    xy = np.rint(sample).astype(int) - np.asarray(origin)
    xy[:, 0] = np.clip(xy[:, 0], 0, field.shape[2]-1)
    xy[:, 1] = np.clip(xy[:, 1], 0, field.shape[1]-1)
    return field[:, xy[:, 1], xy[:, 0]].astype(np.float32).mean(axis=1)


def outward_tangent(points, at_start):
    n = min(8, len(points)-1)
    if n <= 0:
        return np.asarray([0.0, 1.0], np.float32)
    vector = points[0] - points[n] if at_start else points[-1] - points[-n-1]
    norm = np.linalg.norm(vector)
    return vector / norm if norm else np.asarray([0.0, 1.0], np.float32)


def orientation_vector(field, points, at_start, origin):
    prediction = endpoint_field(field, points, at_start, origin)
    norm = float(np.linalg.norm(prediction))
    if norm < 1e-6:
        return np.zeros(2, np.float32)
    prediction /= norm

    return prediction


def orientation_agreement(prediction, chord):
    dx, dy = chord
    chord_double = np.asarray([dx*dx-dy*dy, 2*dx*dy], np.float32)
    chord_double /= max(float(np.linalg.norm(chord_double)), 1e-6)
    return float(np.dot(prediction, chord_double))


def endpoint_embedding(segment, embedding, at_start):
    return endpoint_field(embedding, segment.points, at_start, segment.origin)


def link_multitask(segments, rgb, orientation, embedding, max_gap, embedding_limit):
    if not segments:
        return []
    endpoints = []
    descriptors = []
    for segment_id, segment in enumerate(segments):
        for at_start in (True, False):
            point = segment.points[0] if at_start else segment.points[-1]
            endpoints.append(point.astype(np.float32))
            descriptors.append({
                'segment': segment_id, 'at_start': at_start, 'point': point.astype(np.float32),
                'tangent': outward_tangent(segment.points, at_start),
                'orientation': orientation_vector(orientation, segment.points, at_start, segment.origin),
                'embedding': endpoint_embedding(segment, embedding, at_start),
                'color': segment.color,
            })
    endpoint_points = np.asarray(endpoints)
    tree = cKDTree(endpoint_points)
    candidates = []
    tangent_gate = math.sqrt(0.5)
    for source_id, source in enumerate(descriptors):
        nearby = tree.query_ball_point(source['point'], math.hypot(max_gap, 20.0))
        for target_id in nearby:
            if source_id == target_id:
                continue
            target = descriptors[target_id]
            a, b = source['segment'], target['segment']
            if a == b or source['at_start'] or not target['at_start']:
                continue
            dx, dy = target['point'] - source['point']
            if not (-4.0 <= dy <= max_gap) or math.hypot(dx, dy) == 0 or abs(dx) > 20:
                continue
            chord = np.asarray([dx, dy], np.float32) / math.hypot(dx, dy)
            if float(np.dot(source['tangent'], chord)) < tangent_gate:
                continue
            if float(np.dot(target['tangent'], -chord)) < tangent_gate:
                continue
            source_agreement = orientation_agreement(source['orientation'], chord)
            target_agreement = orientation_agreement(target['orientation'], -chord)
            if source_agreement < 0.0 or target_agreement < 0.0:
                continue
            color_distance = float(np.linalg.norm(source['color'] - target['color']))
            if color_distance > 45.0:
                continue
            embedding_distance = float(np.linalg.norm(source['embedding'] - target['embedding']))
            if embedding_distance > embedding_limit:
                continue
            orientation_cost = (2.0 - source_agreement - target_agreement) / 2.0
            cost = (orientation_cost + embedding_distance / max(embedding_limit, 1.0)
                    + color_distance / 45.0 + math.hypot(dx, dy) / max_gap)
            candidates.append((cost, a, b, math.hypot(dx, dy)))
    candidates.sort()
    successor = {}
    predecessor = set()
    for _, source, target, _ in candidates:
        if source in successor or target in predecessor:
            continue
        current = target
        cyclic = False
        while current in successor:
            current = successor[current]
            if current == source:
                cyclic = True
                break
        if current == source:
            cyclic = True
        if cyclic:
            continue
        successor[source] = target
        predecessor.add(target)
    output = []
    visited = set()
    for first in range(len(segments)):
        if first in predecessor or first in visited:
            continue
        current = first
        line = []
        while current not in visited:
            visited.add(current)
            points = segments[current].points.tolist()
            if line and math.hypot(points[0][0]-line[-1][0], points[0][1]-line[-1][1]) > 6:
                line.append(None)
            line.extend(points)
            if current not in successor:
                break
            current = successor[current]
        length = curve_length(line)
        if length >= 50:
            output.append((length, line))
    output.sort(key=lambda item: item[0], reverse=True)
    return [line for _, line in output[:MAX_CURVES]]


def score_one(row, curves):
    gt = metric._parse_curves(row['curves'], ValueError, 'solution')
    zone = metric._parse_zone(row['zone'])
    pred_json = json.dumps(curves, separators=(',', ':'))
    native = metric._native_windows(gt, metric._parse_curves(pred_json, ValueError, 'submission'), zone, metric.WINDOW)
    if native is None:
        raise RuntimeError('official native metric windows unavailable for requested scoring')
    windows, _ = native
    score = metric._summarize(windows, None, False, False)
    pair_count = sum(item[1] for item in windows)
    missed = sum(item[2] for item in windows)
    spurious = sum(item[3] for item in windows)
    pair_sum_f = sum(item[0] * (item[1] + 0.5*item[2] + 0.5*item[3]) for item in windows)
    return {'curve_pq': score, 'scored_windows': len(windows), 'pairs': pair_count,
            'missed': missed, 'spurious': spurious, 'pair_sum_f': pair_sum_f,
            'predicted_curves': len(curves)}


def sample_centerline(row, fields, origin, seed):
    zone = metric._parse_zone(row['zone'])
    parsed = metric._parse_curves(row['curves'], ValueError, 'solution')
    samples = []
    part_points = []
    gap_endpoints = []
    sample_counts = {'sampled_1px_points': 0, 'inside_zone': 0, 'inside_cache': 0}
    for curve_id, curve in enumerate(parsed):
        curve_records = []
        for part_id, part in enumerate(curve):
            points = metric._sample(part)
            sample_counts['sampled_1px_points'] += len(points)
            if len(points) < 2:
                continue
            tangent = np.gradient(points, axis=0)
            norm = np.linalg.norm(tangent, axis=1, keepdims=True)
            tangent = tangent / np.maximum(norm, 1e-8)
            truth = np.column_stack((tangent[:, 0]**2 - tangent[:, 1]**2, 2*tangent[:, 0]*tangent[:, 1]))
            local = np.rint(points).astype(np.int64) - np.asarray(origin)
            valid = ((local[:, 0] >= 0) & (local[:, 0] < fields.shape[2])
                     & (local[:, 1] >= 0) & (local[:, 1] < fields.shape[1]))
            in_zone = np.zeros(len(points), bool)
            for left, top, right, bottom in zone:
                in_zone |= ((points[:, 0] >= left) & (points[:, 0] <= right)
                            & (points[:, 1] >= top) & (points[:, 1] <= bottom))
            sample_counts['inside_zone'] += int(in_zone.sum())
            keep = valid & in_zone
            sample_counts['inside_cache'] += int(keep.sum())
            if not keep.any():
                continue
            rec = {'curve': curve_id, 'part': part_id, 'xy': points[keep], 'local': local[keep],
                   'truth': truth[keep], 'ambiguous': np.zeros(int(keep.sum()), bool)}
            curve_records.append(rec)
            part_points.append(rec)
        if curve_records:
            samples.extend(curve_records)
        if len(curve) > 1:
            for left_part, right_part in zip(curve[:-1], curve[1:]):
                gap_endpoints.extend((left_part[-1], right_part[0]))
    if not part_points:
        return {'records': [], 'orientation': {}, 'embedding': {}, 'counts': sample_counts}

    for record in part_points:
        xy = record['xy']
        if gap_endpoints:
            ends = np.asarray(gap_endpoints, np.float32)
            distances, _ = cKDTree(ends).query(xy, k=1)
            record['ambiguous'] |= distances <= 4.0

    # Mark proximity between separate GT parts, including continuation parts across an annotation gap.
    boxes = []
    for record in part_points:
        xy = record['xy']
        boxes.append((xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()))
    trees = [cKDTree(record['xy']) for record in part_points]
    for first in range(len(part_points)):
        ax0, ay0, ax1, ay1 = boxes[first]
        for second in range(first+1, len(part_points)):
            if part_points[first]['curve'] == part_points[second]['curve']:
                continue
            bx0, by0, bx1, by1 = boxes[second]
            if ax1+4 < bx0 or bx1+4 < ax0 or ay1+4 < by0 or by1+4 < ay0:
                continue
            distances, indices = trees[second].query(part_points[first]['xy'], k=1, distance_upper_bound=4.0)
            close = np.isfinite(distances)
            if close.any():
                part_points[first]['ambiguous'][close] = True
                part_points[second]['ambiguous'][indices[close]] = True

    orient_all = []
    orient_clear = []
    by_curve = {}
    curve_embedding = {}
    curve_xy = {}
    for record in samples:
        local = record['local']
        predicted = fields[1:3, local[:, 1], local[:, 0]].astype(np.float32).T
        cosines = np.sum(predicted * record['truth'], axis=1) / np.maximum(np.linalg.norm(predicted, axis=1), 1e-8)
        cosines = np.clip(cosines, -1, 1)
        orient_all.extend(cosines.tolist())
        orient_clear.extend(cosines[~record['ambiguous']].tolist())
        by_curve.setdefault(record['curve'], []).extend(cosines[~record['ambiguous']].tolist())
        embeddings = fields[3:7, local[:, 1], local[:, 0]].astype(np.float32).T
        coords = record['xy'].astype(np.float32)
        curve_embedding.setdefault(record['curve'], []).append(embeddings)
        curve_xy.setdefault(record['curve'], []).append(coords)

    means = [float(np.mean(values)) for values in by_curve.values() if values]
    rng = np.random.default_rng(seed)
    sampled_emb, sampled_xy = {}, {}
    for curve_id, arrays in curve_embedding.items():
        emb = np.concatenate(arrays)
        xy = np.concatenate(curve_xy[curve_id])
        if len(emb) > 64:
            indices = np.sort(rng.choice(len(emb), 64, replace=False))
            emb, xy = emb[indices], xy[indices]
        sampled_emb[curve_id] = emb
        sampled_xy[curve_id] = xy

    intra = []
    for emb in sampled_emb.values():
        if len(emb) > 1:
            left, right = np.triu_indices(len(emb), 1)
            intra.extend(np.linalg.norm(emb[left] - emb[right], axis=1).tolist())

    ids = sorted(sampled_emb)
    pair_total = math.comb(len(ids), 2)
    pair_indices = np.arange(pair_total)
    if pair_total > 4096:
        pair_indices = np.sort(rng.choice(pair_total, 4096, replace=False))

    def pair_from_index(pair_index):
        first = int((2*len(ids)-1-math.sqrt((2*len(ids)-1)**2-8*pair_index))//2)
        previous = first*(2*len(ids)-first-1)//2
        return ids[first], ids[first+1+int(pair_index-previous)]

    all_pairs = [pair_from_index(index) for index in pair_indices]
    inter, near_inter = [], []
    boxes = {}
    for curve_id in ids:
        xy = np.concatenate(curve_xy[curve_id])
        boxes[curve_id] = (xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max())
    ordered_ids = sorted(ids, key=lambda curve_id: boxes[curve_id][0])
    nearby_candidates = []
    for position, first in enumerate(ordered_ids):
        ax0, ay0, ax1, ay1 = boxes[first]
        for second in ordered_ids[position+1:]:
            bx0, by0, bx1, by1 = boxes[second]
            if bx0-ax1 > 120:
                break
            gap_x = max(0.0, ax0-bx1, bx0-ax1)
            gap_y = max(0.0, ay0-by1, by0-ay1)
            if math.hypot(gap_x, gap_y) <= 120:
                nearby_candidates.append((first, second))
    if len(nearby_candidates) > 4096:
        selected_indices = np.sort(rng.choice(len(nearby_candidates), 4096, replace=False))
        nearby_candidates = [nearby_candidates[index] for index in selected_indices]
    for first, second in all_pairs:
        ea, eb = sampled_emb[first], sampled_emb[second]
        count = min(16, max(len(ea), len(eb)))
        ia = rng.integers(0, len(ea), count)
        ib = rng.integers(0, len(eb), count)
        inter.extend(np.linalg.norm(ea[ia] - eb[ib], axis=1).tolist())
    for first, second in nearby_candidates:
        first_xy = np.concatenate(curve_xy[first])
        second_xy = np.concatenate(curve_xy[second])
        first_emb = np.concatenate(curve_embedding[first])
        second_emb = np.concatenate(curve_embedding[second])
        tree = cKDTree(second_xy)
        count = min(16, len(first_xy))
        indices = np.sort(rng.choice(len(first_xy), count, replace=False))
        distances, nearest = tree.query(first_xy[indices], k=1, distance_upper_bound=120)
        keep = np.isfinite(distances)
        if keep.any():
            near_inter.extend(np.linalg.norm(first_emb[indices[keep]] - second_emb[nearest[keep]], axis=1).tolist())

    def distribution(values):
        if not values:
            return {'samples': 0, 'p10': None, 'median': None, 'p90': None}
        array = np.asarray(values, np.float64)
        return {'samples': len(array), 'p10': float(np.percentile(array, 10)),
                'median': float(np.median(array)), 'p90': float(np.percentile(array, 90))}

    orientation = {
        'sampling': 'metric._sample on each independent curve part at STEP=1px, then rint to nearest cache pixel',
        'valid_foreground_1px_samples': len(orient_all),
        'ambiguous_pixels': len(orient_all)-len(orient_clear),
        'all_pixels_weighted': {'mean': float(np.mean(orient_all)), 'median': float(np.median(orient_all))},
        'unambiguous_pixels_weighted': {'mean': float(np.mean(orient_clear)) if orient_clear else None,
                                        'median': float(np.median(orient_clear)) if orient_clear else None,
                                        'pixels': len(orient_clear)},
        'unambiguous_curve_equal_weighted': {'mean': float(np.mean(means)) if means else None,
                                              'median': float(np.median(means)) if means else None,
                                              'curves': len(means)},
        'ambiguity_rule': 'within 4px of any independent-part endpoint or any other GT part',
    }
    embedding = {
        'sampling': 'seeded up-to-64 1px GT samples per curve, up to 4096 uniformly sampled curve pairs, up to 16 points per pair',
        'seed': seed,
        'intra_same_gt_curve_4d_l2': distribution(intra),
        'inter_different_gt_curve_4d_l2': distribution(inter),
        'near_inter_different_curve_coordinates_within_120px_4d_l2': distribution(near_inter),
        'inter_curve_pairs_sampled': len(all_pairs),
        'inter_curve_pairs_total': pair_total,
        'near_inter_curve_pairs_sampled': len(nearby_candidates),
        'near_inter_rule': 'different GT curve pairs with bounding boxes within 120px, then nearest 1px-resampled coordinates within 120px; at most 16 samples per pair',
    }
    sample_counts['separate_parts'] = len(part_points)
    sample_counts['gt_curves'] = len(curve_embedding)
    return {'records': samples, 'orientation': orientation, 'embedding': embedding, 'counts': sample_counts,
            '_sampled_intra': intra, '_sampled_inter': inter, '_sampled_near_inter': near_inter,
            '_orientation_all': orient_all, '_orientation_clear': orient_clear,
            '_curve_orientation_means': means}


def smoke_checks(rows, checkpoint_meta):
    sample = metric._parse_curves([[[10, 10], [10, 20], None, [10, 100], [10, 110]]], ValueError, 'smoke')
    resampled = [metric._sample(part) for part in sample[0]]
    if len(resampled) != 2 or any(np.any((part[:, 1] > 20) & (part[:, 1] < 100)) for part in resampled):
        raise RuntimeError('null gap was bridged in GT sampling')
    zone = np.asarray([[0.0, 0.0, 100.0, 100.0]])
    gt = metric._parse_curves([[[10, 0], [10, 100]]], ValueError, 'smoke')
    pred_json = json.dumps([[[10, 0], [10, 100]]], separators=(',', ':'))
    windows = metric._native_windows(gt, metric._parse_curves(pred_json, ValueError, 'submission'), zone, 1600)
    if windows is None or abs(metric._summarize(windows[0], None, False, False) - 1.0) > 1e-12:
        raise RuntimeError('official metric manual perfect-match sample failed')
    fake_orientation = np.zeros((2, 120, 64), np.float32)
    fake_orientation[0] = -1.0
    fake_embedding = np.zeros((4, 120, 64), np.float32)
    fake_rgb = np.zeros((120, 64, 3), np.uint8)
    first = Segment([[10, 0], [10, 50]], [0, 0, 0], (0, 0))
    second = Segment([[10, 58], [10, 108]], [0, 0, 0], (0, 0))
    joined = link_multitask([first, second], fake_rgb, fake_orientation, fake_embedding, 60, 1.5)
    if len(joined) != 1 or None not in joined[0]:
        raise RuntimeError('stitcher did not preserve a >6px gap as null')
    row = rows[0]
    fields, origin, timing = infer(MODEL, row)
    save_cache(row['id'], fields, origin, row, timing, checkpoint_meta)
    loaded = load_cache(row['id'], row, checkpoint_meta)
    if loaded is None:
        raise RuntimeError('cache round trip failed')
    cached, cached_origin, _ = loaded
    if cached.dtype != np.float16 or cached.shape != fields.shape or cached_origin != origin:
        raise RuntimeError('cache shape/dtype/origin mismatch')
    diagnostics = sample_centerline(row, cached, cached_origin, SEED)
    mapping_ok = all(np.array_equal(np.rint(record['xy']).astype(np.int64),
                                    record['local'] + np.asarray(cached_origin))
                     for record in diagnostics['records'])
    if not mapping_ok:
        raise RuntimeError('GT row/column to cache origin mapping failed')
    return {
        'id': row['id'], 'model_shape': list(fields.shape), 'cache_dtype': str(cached.dtype),
        'origin': list(origin), 'cache_round_trip': True, 'null_gap_sampling': True,
        'official_metric_perfect_pair_score': 1.0, 'inference_seconds': timing['inference_seconds'],
        'predicted_gap_null_test': True,
        'coordinate_origin_round_trip': mapping_ok,
        'gt_row_column_mapping': diagnostics['counts'],
    }


def checkpoint_signature():
    state = CHECKPOINT.stat()
    return {'path': str(CHECKPOINT), 'bytes': state.st_size, 'mtime_ns': state.st_mtime_ns}


def load_model():
    model = Unet(encoder_name='tu-convnext_small', encoder_weights=None, in_channels=4, classes=7)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device='cuda', memory_format=torch.channels_last).eval()
    return model, int(checkpoint.get('epoch', 0))


def estimated_cache_bytes(rows):
    total = 0
    for row in rows:
        with Image.open(RAW / 'train_images_b12' / f"{row['id']}.tif") as image:
            width, height = image.size
        zone = metric._parse_zone(row['zone'])
        x0, y0, x1, y1 = zone_roi(zone, (width, height))
        total += (x1-x0) * (y1-y0) * 14
    return total


def estimate_only(rows):
    needed = estimated_cache_bytes(rows)
    available = shutil.disk_usage(CACHE.parent).free
    print(json.dumps({'limit': len(rows), 'well_ids': [row['id'] for row in rows],
                      'estimated_cache_bytes': needed, 'estimated_cache_gib': needed/1024**3,
                      'cache_filesystem_available_bytes': available,
                      'cache_filesystem_available_gib': available/1024**3,
                      'fits_available_space': needed < available}, indent=2))


def run(rows, checkpoint_meta, smoke=False):
    global MODEL
    model, epoch = load_model()
    MODEL = model
    metric_config = {'window': metric.WINDOW, 'step': metric.STEP, 'tau': metric.TAU,
                     'pair_f_min': metric.PAIR_F_MIN}
    if metric_config != {'window': 1600, 'step': 1.0, 'tau': 4.0, 'pair_f_min': 0.5}:
        raise RuntimeError(f'unexpected official metric settings {metric_config}')
    if smoke:
        return {'complete': False, 'smoke': smoke_checks(rows, checkpoint_meta), 'metric': metric_config}

    config_rows = []
    cache_timings = {}
    for index, row in enumerate(rows, 1):
        wid = row['id']
        cached = load_cache(wid, row, checkpoint_meta)
        if cached is None:
            fields, origin, timing = infer(model, row)
            save_cache(wid, fields, origin, row, timing, checkpoint_meta)
            cached = load_cache(wid, row, checkpoint_meta)
            if cached is None:
                raise RuntimeError(f'newly written cache failed verification for {wid}')
            event('cache_written', id=wid, shape=list(fields.shape[1:]), origin=list(origin),
                  bytes=sum((cache_folder(wid)/name).stat().st_size for name in ('probability.npy','orientation.npy','embedding.npy')))
        else:
            event('cache_reused', id=wid)
        fields, origin, timing = cached
        cache_timings[wid] = timing
        with Image.open(RAW / 'train_images_b12' / f'{wid}.tif') as image:
            x0, y0 = origin
            rgb = np.asarray(image.convert('RGB').crop((x0, y0, x0+fields.shape[2], y0+fields.shape[1])))
        pending = []
        for max_gap, embedding_limit in itertools.product(GAPS, EMBEDDING_LIMITS):
            key = f'g{max_gap}_e{embedding_limit:g}'
            result_file = OUT / 'postprocess_cache' / key / f'{wid}.json'
            if result_file.is_file():
                try:
                    record = json.loads(result_file.read_text())
                    if record.get('id') == wid and record.get('link_version') == LINK_VERSION:
                        config_rows.append((key, record))
                        continue
                except (OSError, json.JSONDecodeError):
                    pass
            pending.append((key, result_file, max_gap, embedding_limit))
        if pending:
            zone = zone_mask(metric._parse_zone(row['zone']), origin, fields.shape[1:])
            segments = v1_segments(fields[0], zone, rgb, THRESHOLD, origin)
        else:
            segments = []
        for key, result_file, max_gap, embedding_limit in pending:
            began = time.perf_counter()
            curves = link_multitask(segments, rgb, fields[1:3], fields[3:7], max_gap, embedding_limit)
            score = score_one(row, curves)
            record = {'id': wid, 'link_version': LINK_VERSION, 'curves': curves, **score,
                      'postprocess_seconds': time.perf_counter()-began,
                      'inference_seconds': timing['inference_seconds']}
            atomic_json(result_file, record)
            config_rows.append((key, record))
        event('well_complete', done=index, total=len(rows), id=wid)

    inference_phase_end = time.perf_counter()
    diagnostics = []
    pooled_intra, pooled_inter, pooled_near_inter = [], [], []
    pooled_orientation_all, pooled_orientation_clear, pooled_curve_orientation = [], [], []
    for index, row in enumerate(rows, 1):
        fields, origin, _ = load_cache(row['id'], row, checkpoint_meta)
        diag = sample_centerline(row, fields, origin, SEED + index)
        diagnostics.append({'id': row['id'], 'counts': diag['counts'],
                            'orientation': diag['orientation'], 'embedding': diag['embedding']})
        pooled_intra.extend(diag['_sampled_intra'])
        pooled_inter.extend(diag['_sampled_inter'])
        pooled_near_inter.extend(diag['_sampled_near_inter'])
        pooled_orientation_all.extend(diag['_orientation_all'])
        pooled_orientation_clear.extend(diag['_orientation_clear'])
        pooled_curve_orientation.extend(diag['_curve_orientation_means'])
        event('diagnostics_complete', done=index, total=len(rows), id=row['id'])

    diagnostic_phase_end = time.perf_counter()
    summaries = []
    for max_gap, embedding_limit in itertools.product(GAPS, EMBEDDING_LIMITS):
        key = f'g{max_gap}_e{embedding_limit:g}'
        records = [json.loads((OUT/'postprocess_cache'/key/f"{row['id']}.json").read_text()) for row in rows]
        scored = [record for record in records if record['curve_pq'] is not None]
        windows = sum(record['scored_windows'] for record in scored)
        pairs = sum(record['pairs'] for record in scored)
        missed = sum(record['missed'] for record in scored)
        spurious = sum(record['spurious'] for record in scored)
        summaries.append({
            'max_gap': max_gap, 'embedding_max_distance': embedding_limit,
            'scored_wells': len(scored), 'scored_windows': windows,
            'curve_pq_equal_well_mean': float(np.mean([record['curve_pq'] for record in scored])) if scored else None,
            'delta_vs_exp003_v1_pq': float(np.mean([record['curve_pq'] for record in scored]) - 0.351614) if scored else None,
            'delta_vs_exp002_v1_pq': float(np.mean([record['curve_pq'] for record in scored]) - 0.367070) if scored else None,
            'mean_pairs_per_scored_window': pairs/max(windows, 1),
            'mean_missed_per_scored_window': missed/max(windows, 1),
            'mean_spurious_per_scored_window': spurious/max(windows, 1),
            'matched_pair_mean_f': sum(record['pair_sum_f'] for record in scored)/max(pairs, 1),
            'mean_predicted_curves': float(np.mean([record['predicted_curves'] for record in records])),
            'postprocess_seconds': float(sum(record['postprocess_seconds'] for record in records)),
            'per_well': [{key: value for key, value in record.items() if key != 'curves'} for record in records],
        })
    inference_seconds = float(sum(timing['inference_seconds'] for timing in cache_timings.values()))
    actual_cache_bytes = sum(path.stat().st_size for path in CACHE.glob('*/*.npy'))
    result = {
        'complete': True, 'requested_limit': len(rows), 'finished_wells': len(rows),
        'strict_limit_le_50': len(rows) <= 50, 'well_ids': [row['id'] for row in rows],
        'log_path': str(LOG), 'exit_path': str(EXIT),
        'checkpoint': str(CHECKPOINT), 'checkpoint_epoch': epoch,
        'model': 'smp.Unet(tu-convnext_small), in_channels=4, classes=7',
        'sliding_window': {'tile': TILE, 'stride': STRIDE, 'batch': BATCH, 'precision': 'bfloat16',
                           'aggregation': 'uniform mean', 'scope': 'zone bounding box'},
        'cache': {'path': str(CACHE), 'format': 'separate .npy arrays per well',
                  'arrays': {'probability': 'float16 HxW', 'orientation': 'float16 2xHxW',
                             'embedding': 'float16 4xHxW'}, 'expected_bytes': estimated_cache_bytes(rows),
                  'actual_bytes': actual_cache_bytes, 'verified_wells': len(rows)},
        'timing': {'inference_seconds_total': inference_seconds,
                   'link_and_score_seconds_total_across_six_configs': float(sum(
                       record['postprocess_seconds'] for summary in summaries for record in summary['per_well']
                   )),
                   'inference_and_postprocessing_wall_seconds': inference_phase_end-START,
                   'diagnostics_wall_seconds': diagnostic_phase_end-inference_phase_end,
                   'report_generation_wall_seconds': time.perf_counter()-diagnostic_phase_end,
                   'current_invocation_wall_seconds': time.perf_counter()-START,
                   'logged_execution_sessions': logged_execution_seconds()},
        'metric': metric_config,
        'v1_link_settings': {'probability_threshold': THRESHOLD, 'degree_3_plus_pixels_removed': True,
                             'segment_ordering': 'eval_b12_v2.order_component and approximate_polygon tolerance 1.5',
                             'geometry_gate': 'dy in [-4,max_gap], abs(dx)<=20, endpoint tangent cosine >= sqrt(0.5)',
                             'orientation_gate': 'each endpoint double-angle cosine >= 0',
                             'embedding_gate_l2': list(EMBEDDING_LIMITS), 'rgb_l2_max': 45,
                             'linking': 'greedy one-to-one, directed acyclic', 'gap_marker_if_distance_gt': 6,
                             'minimum_length': 50, 'max_curves': MAX_CURVES},
        'baselines': {'exp003_v1_curve_pq': 0.351614, 'exp002_v1_curve_pq': 0.367070},
        'configs': summaries,
        'diagnostic_summary': diagnostics,
        'diagnostic_aggregate': {
            'orientation_all_foreground_pixel_weighted': distribution_summary(pooled_orientation_all),
            'orientation_unambiguous_pixel_weighted': distribution_summary(pooled_orientation_clear),
            'orientation_unambiguous_curve_equal_weighted': distribution_summary(pooled_curve_orientation),
            'embedding_intra': distribution_summary(pooled_intra),
            'embedding_inter': distribution_summary(pooled_inter),
            'embedding_near_inter': distribution_summary(pooled_near_inter),
        },
    }
    atomic_json(REPORT, result)
    return result


def distribution_summary(values):
    if not values:
        return {'samples': 0, 'p10': None, 'median': None, 'p90': None}
    array = np.asarray(values, np.float64)
    return {'samples': len(array), 'p10': float(np.percentile(array, 10)),
            'median': float(np.median(array)), 'p90': float(np.percentile(array, 90))}


def logged_execution_seconds():
    if not LOG.is_file():
        return None
    session_maxima = []
    current_maximum = 0.0
    previous = None
    with LOG.open() as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            elapsed = record.get('elapsed_seconds')
            if elapsed is None:
                continue
            elapsed = float(elapsed)
            if previous is not None and elapsed < previous - 1.0:
                session_maxima.append(current_maximum)
                current_maximum = 0.0
            current_maximum = max(current_maximum, elapsed)
            previous = elapsed
    if current_maximum:
        session_maxima.append(current_maximum)
    return {'seconds': float(sum(session_maxima)), 'sessions': len(session_maxima),
            'method': 'sum of maximum elapsed_seconds event per append-only log run'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--estimate-only', action='store_true')
    args = parser.parse_args()
    rows = load_rows(args.limit)
    if args.estimate_only:
        estimate_only(rows)
        return 0
    signature = checkpoint_signature()
    if args.smoke:
        result = run(rows[:1], signature, smoke=True)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    result = run(rows, signature)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['complete'] and len(result['well_ids']) == args.limit else 2


START = time.perf_counter()
MODEL = None


if __name__ == '__main__':
    try:
        result_code = main()
        EXIT.write_text(f'{result_code}\n')
        raise SystemExit(result_code)
    except Exception:
        traceback.print_exc()
        EXIT.write_text('1\n')
        raise
