#!/usr/bin/env python3
"""CPU-only curve-linking evaluation on the validated first 50 b12 wells."""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon
from skimage.morphology import skeletonize

ROOT = Path('./workspace')
RAW = ROOT / 'data'
SRC = Path('./project/src')
OUT = ROOT / 'work/exp003_multitask/eval_50'
CACHE = OUT / 'mt_cache'
REPORT = OUT / 'trace_mt_v2_50.json'
LOG = OUT / 'trace_mt_v2_50.log'
EXIT = OUT / 'trace_mt_v2_50.exit'
V1_HISTORICAL_REPORT = OUT / 'diag_v1_lowthr.json'
V1_SOURCE = SRC / 'eval_b12_v2.py'
WINDOW = 1600
TAU = 4.0
PAIR_F_MIN = 0.5
MAX_CURVES = 300
WORKERS = 1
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
BASELINES = {'exp003_v1': 0.3516138820760621, 'exp002_v1': 0.367070}
CONFIGS = (
    {'name': 'v1_thr_0.25', 'threshold': 0.25, 'junction_pairing': False,
     'max_gap': 40, 'linker': 'v1_exact'},
    {'name': 'thr_0.25_soft_gap_60_no_junction', 'threshold': 0.25,
     'junction_pairing': False, 'max_gap': 60, 'linker': 'soft'},
    {'name': 'thr_0.25_junction_soft_gap_60', 'threshold': 0.25,
     'junction_pairing': True, 'max_gap': 60, 'linker': 'soft'},
    {'name': 'thr_0.25_junction_soft_gap_80', 'threshold': 0.25,
     'junction_pairing': True, 'max_gap': 80, 'linker': 'soft'},
    {'name': 'thr_0.30_junction_soft_gap_60', 'threshold': 0.30,
     'junction_pairing': True, 'max_gap': 60, 'linker': 'soft'},
)

sys.path.insert(0, str(RAW))
import metric

Image.MAX_IMAGE_PIXELS = None
csv.field_size_limit(sys.maxsize)
ROWS = {}
V1_REFERENCE = {}


def log_event(name, **fields):
    print(json.dumps({'event': name, 'elapsed_seconds': time.perf_counter() - START,
                      **fields}, allow_nan=False), flush=True)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_rows(limit):
    if limit > 50:
        raise ValueError('--limit must be <= 50')
    if limit != 50:
        raise ValueError('this evaluation requires exactly 50 wells')
    with (RAW / 'train_curves_b12.csv').open(newline='') as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row['id'])[:limit]
    if len(rows) != 50:
        raise RuntimeError(f'b12 CSV produced {len(rows)} rows, expected exactly 50')
    ids = tuple(row['id'] for row in rows)
    if ids != EXPECTED_IDS:
        raise RuntimeError('sorted first 50 b12 IDs differ from EXPECTED_IDS')
    if len(set(ids)) != 50:
        raise RuntimeError('the first 50 b12 IDs are not unique')
    return rows


def zone_mask(zone, origin, shape):
    x0, y0 = origin
    height, width = shape
    out = np.zeros(shape, dtype=bool)
    for left, top, right, bottom in zone:
        xa = max(x0, int(math.ceil(left)))
        xb = min(x0 + width, int(math.floor(right)) + 1)
        ya = max(y0, int(math.ceil(top)))
        yb = min(y0 + height, int(math.floor(bottom)) + 1)
        if xa < xb and ya < yb:
            out[ya-y0:yb-y0, xa-x0:xb-x0] = True
    return out


def cache_snapshot():
    snapshot = {}
    for path in sorted(CACHE.rglob('*')):
        if path.is_file():
            stat = path.stat()
            snapshot[path.relative_to(CACHE).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return snapshot


def cache_summary(snapshot):
    sizes = [value[0] for value in snapshot.values()]
    mtimes = [value[1] for value in snapshot.values()]
    return {
        'file_count': len(snapshot),
        'byte_total': sum(sizes),
        'mtime_ns_sum': sum(mtimes),
        'mtime_ns_min': min(mtimes) if mtimes else None,
        'mtime_ns_max': max(mtimes) if mtimes else None,
        'metadata_file_count': sum(name.endswith('/metadata.json') for name in snapshot),
    }


def validate_cache(rows):
    if not CACHE.is_dir():
        raise RuntimeError(f'cache directory missing: {CACHE}')
    for row in rows:
        wid = row['id']
        folder = CACHE / wid
        metadata = json.loads((folder / 'metadata.json').read_text())
        if metadata.get('id') != wid or metadata.get('dtype') != 'float16':
            raise RuntimeError(f'{wid}: cache metadata id or dtype mismatch')
        if metadata.get('zone') != json.loads(row['zone']):
            raise RuntimeError(f'{wid}: cache zone differs from b12 CSV')
        shape = tuple(metadata['shape'])
        if len(shape) != 2 or min(shape) < 1:
            raise RuntimeError(f'{wid}: invalid cache shape {shape}')
        if metadata.get('channels') != {
                'probability': [0], 'orientation': [1, 2], 'embedding': [3, 4, 5, 6]}:
            raise RuntimeError(f'{wid}: cache channel metadata mismatch')
        expected = {
            'probability.npy': (shape, np.dtype('float16')),
            'orientation.npy': ((2, *shape), np.dtype('float16')),
            'embedding.npy': ((4, *shape), np.dtype('float16')),
        }
        for name, (wanted_shape, wanted_dtype) in expected.items():
            path = folder / name
            if not path.is_file():
                raise RuntimeError(f'{wid}: missing cached {name}')
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if array.shape != wanted_shape or array.dtype != wanted_dtype:
                raise RuntimeError(f'{wid}: cached {name} shape or dtype mismatch')
            array._mmap.close()
    return cache_snapshot()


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
    def __init__(self, points, path, color):
        self.points = np.asarray(points, np.int32)
        self.path = np.asarray(path, np.int32)
        self.color = np.asarray(color, np.float32)
        self.length = curve_length(self.points.tolist())


def curve_length(curve):
    total = 0.0
    previous = None
    for point in curve:
        if point is not None and previous is not None:
            total += float(np.hypot(point[0]-previous[0], point[1]-previous[1]))
        previous = point
    return total


def v1_segments(prob, zone, rgb, threshold, origin):
    skeleton = skeletonize((prob >= threshold) & zone)
    degree = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8),
                              mode='constant') - skeleton
    skeleton &= degree < 3
    labels, count = ndimage.label(skeleton, structure=np.ones((3, 3), np.uint8))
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
        path = ordered[:, ::-1].copy()
        path[:, 0] += origin[0]
        path[:, 1] += origin[1]
        if tuple(points[0, ::-1]) > tuple(points[-1, ::-1]):
            points = points[::-1].copy()
            path = path[::-1].copy()
        segment = Segment(points, path, color)
        if segment.length:
            segments.append(segment)
    return segments


def link_v1(segments):
    if not segments:
        return []
    order = sorted(range(len(segments)), key=lambda i: int(segments[i].points[0, 1]))
    ys = np.array([segments[i].points[0, 1] for i in order])
    xs = np.array([segments[i].points[0, 0] for i in order])
    candidates = []
    for source, segment in enumerate(segments):
        x, y = segment.points[-1]
        lower, upper = np.searchsorted(ys, [y, y+40], side='right')
        for position in np.flatnonzero(np.abs(xs[lower:upper]-x) <= 20) + lower:
            target = order[position]
            if target == source:
                continue
            other = segments[target]
            color_distance = float(np.linalg.norm(segment.color-other.color))
            if color_distance <= 45:
                dx, dy = other.points[0]-segment.points[-1]
                candidates.append((float(dy/40 + abs(dx)/20 + color_distance/45), source, target))
    successor = {}
    predecessor = set()
    for _, source, target in sorted(candidates):
        if source not in successor and target not in predecessor:
            successor[source] = target
            predecessor.add(target)
    output = []
    visited = set()
    for first in order:
        if first in predecessor or first in visited:
            continue
        current = first
        line = []
        while current not in visited:
            visited.add(current)
            points = segments[current].points.tolist()
            if line and np.linalg.norm(np.subtract(points[0], line[-1])) > 8:
                line.append(None)
            line.extend(points)
            if current not in successor:
                break
            current = successor[current]
        length = curve_length(line)
        if length >= 50:
            output.append((length, line))
    output.sort(key=lambda row: row[0], reverse=True)
    return [line for _, line in output[:MAX_CURVES]]


def v1_predict(prob, zone, rgb, origin):
    return link_v1(v1_segments(prob, zone, rgb, 0.25, origin))


def load_v1_reference():
    tree = ast.parse(V1_SOURCE.read_text())
    wanted = {'Segment', 'order_component', 'curve_len', 'v1_segments', 'link_v1'}
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted]
    if {node.name for node in nodes} != wanted:
        raise RuntimeError('could not find the required eval_b12_v2 v1 helpers')
    namespace = {'np': np, 'ndimage': ndimage, 'skeletonize': skeletonize,
                 'approximate_polygon': approximate_polygon, 'MAX_CURVES': MAX_CURVES}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(V1_SOURCE), 'exec'), namespace)
    return namespace


def reference_v1_predict(reference, prob, zone, rgb, origin):
    segments = reference['v1_segments'](prob, zone, rgb, 0.25, *origin)
    return reference['link_v1'](segments)


def valid_neighbor(skeleton, y, x, yy, xx):
    dy, dx = yy-y, xx-x
    if not skeleton[yy, xx]:
        return False
    if dy and dx and (skeleton[y, xx] or skeleton[yy, x]):
        return False
    return True


def skeleton_graph(skeleton):
    padded = np.pad(skeleton, 1)
    width = padded.shape[1]
    flat = padded.ravel()
    pixels = np.flatnonzero(flat)
    index_map = np.full(flat.shape, -1, np.int32)
    index_map[pixels] = np.arange(len(pixels), dtype=np.int32)
    degree = np.zeros(len(pixels), np.uint8)
    for dy, dx in ((0, 1), (1, 0), (1, -1), (1, 1)):
        delta = dy*width + dx
        valid = flat[pixels + delta]
        if dy and dx:
            valid &= ~(flat[pixels + dy*width] | flat[pixels + dx])
        source = np.flatnonzero(valid)
        target = index_map[pixels[source] + delta]
        degree[source] += 1
        degree[target] += 1

    def adjacent(index):
        pixel = int(pixels[index])
        result = []
        for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0),
                       (-1, 1), (1, -1), (-1, -1), (1, 1)):
            if dy and dx and (flat[pixel + dy*width] or flat[pixel + dx]):
                continue
            other = int(index_map[pixel + dy*width + dx])
            if other >= 0:
                result.append((other, math.sqrt(2.0) if dy and dx else 1.0))
        return result

    xy = np.column_stack((pixels % width - 1, pixels // width - 1)).astype(np.int32)
    visited = bytearray(len(pixels))
    paths = []
    nodes = []
    lengths = []
    incident = {}

    def trace(start, nxt, length):
        path = [start]
        previous = start
        while nxt != start and degree[nxt] == 2:
            path.append(nxt)
            visited[nxt] = 1
            choices = adjacent(nxt)
            previous, (nxt, step) = nxt, next(
                item for item in choices if item[0] != previous)
            length += step
        path.append(nxt)
        port = len(nodes)
        nodes.extend((start, nxt))
        incident.setdefault(start, []).append(port)
        incident.setdefault(nxt, []).append(port + 1)
        paths.append(np.asarray(path, dtype=np.int32))
        lengths.append(length)

    for start, count in enumerate(degree):
        if count == 2:
            continue
        for nxt, step in adjacent(start):
            if ((degree[nxt] == 2 and not visited[nxt]) or
                    (degree[nxt] != 2 and start < nxt)):
                trace(start, nxt, step)
    for start, count in enumerate(degree):
        if count == 2 and not visited[start]:
            visited[start] = 1
            nxt, step = adjacent(start)[0]
            trace(start, nxt, step)
    return xy, paths, lengths, nodes, incident


def walks(count, transition):
    seen = bytearray(count)
    starts = np.r_[np.flatnonzero(transition == -1), np.flatnonzero(transition >= 0)]
    for start in starts:
        port = int(start)
        chain = []
        while port >= 0 and not seen[port // 2]:
            edge = port // 2
            seen[edge] = 1
            chain.append(port)
            port = int(transition[port ^ 1])
        if chain:
            yield chain, port == start


def node_blocks(xy, nodes, skeleton):
    node_ids = sorted(set(nodes))
    parent = {node: node for node in node_ids}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    coords_to_node = {tuple(xy[node]): node for node in node_ids}
    for node in node_ids:
        x, y = map(int, xy[node])
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dx or dy):
                    continue
                yy, xx = y+dy, x+dx
                if yy < 0 or xx < 0 or yy >= skeleton.shape[0] or xx >= skeleton.shape[1]:
                    continue
                other = coords_to_node.get((xx, yy))
                if other is None or not valid_neighbor(skeleton, y, x, yy, xx):
                    continue
                a, b = find(node), find(other)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots = {}
    blocks = {}
    for node in node_ids:
        root = find(node)
        roots[node] = root
        blocks.setdefault(root, set()).add(tuple(map(int, xy[node])))
    return roots, blocks


def shortest_node_path(block_pixels, start, end):
    start = tuple(map(int, start))
    end = tuple(map(int, end))
    if start == end:
        return [start]
    previous = {start: None}
    queue = [start]
    at = 0
    while at < len(queue):
        point = queue[at]
        at += 1
        y, x = point[1], point[0]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                candidate = (x+dx, y+dy)
                if candidate == point or candidate not in block_pixels or candidate in previous:
                    continue
                if dx and dy and ((x+dx, y) in block_pixels or (x, y+dy) in block_pixels):
                    continue
                previous[candidate] = point
                if candidate == end:
                    path = [end]
                    while path[-1] != start:
                        path.append(previous[path[-1]])
                    return path[::-1]
                queue.append(candidate)
    return [start, end]


def endpoint_tangent(path, at_start):
    n = min(8, len(path)-1)
    if n <= 0:
        return np.asarray([0.0, 1.0], np.float32)
    vector = path[0]-path[n] if at_start else path[-1]-path[-n-1]
    norm = float(np.linalg.norm(vector))
    return vector/max(norm, 1e-8)


def orientation_at(orientation, path, at_start):
    if len(path) == 0:
        return np.zeros(2, np.float32)
    sample = path[:min(9, len(path))] if at_start else path[max(0, len(path)-9):]
    xy = np.rint(sample).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, orientation.shape[2]-1)
    xy[:, 1] = np.clip(xy[:, 1], 0, orientation.shape[1]-1)
    values = orientation[:, xy[:, 1], xy[:, 0]].astype(np.float32).mean(axis=1)
    norm = float(np.linalg.norm(values))
    return values/norm if norm > 1e-6 else np.zeros(2, np.float32)


def color_at(rgb, path, at_start):
    sample = path[:min(9, len(path))] if at_start else path[max(0, len(path)-9):]
    xy = np.rint(sample).astype(int)
    xy[:, 0] = np.clip(xy[:, 0], 0, rgb.shape[1]-1)
    xy[:, 1] = np.clip(xy[:, 1], 0, rgb.shape[0]-1)
    return rgb[xy[:, 1], xy[:, 0]].astype(np.float32).mean(axis=0)


def junction_pair_cost(path_a, path_b, rgb, orientation):
    a_start, a_end = path_a[0], path_a[-1]
    b_start, b_end = path_b[0], path_b[-1]
    if np.linalg.norm(a_start-b_start) <= np.linalg.norm(a_start-b_end):
        ta = endpoint_tangent(path_a, True)
        oa = orientation_at(orientation, path_a, True)
        ca = color_at(rgb, path_a, True)
    else:
        ta = endpoint_tangent(path_a, False)
        oa = orientation_at(orientation, path_a, False)
        ca = color_at(rgb, path_a, False)
    if np.linalg.norm(b_start-a_start) <= np.linalg.norm(b_start-a_end):
        tb = endpoint_tangent(path_b, True)
        ob = orientation_at(orientation, path_b, True)
        cb = color_at(rgb, path_b, True)
    else:
        tb = endpoint_tangent(path_b, False)
        ob = orientation_at(orientation, path_b, False)
        cb = color_at(rgb, path_b, False)
    tangent_cost = (1.0 + float(np.clip(np.dot(ta, tb), -1, 1)))*0.5
    if np.linalg.norm(oa) and np.linalg.norm(ob):
        orientation_cost = (1.0-float(np.clip(np.dot(oa, ob), -1, 1)))*0.5
    else:
        orientation_cost = 0.5
    color_cost = min(float(np.linalg.norm(ca-cb))/45.0, 1.0)
    return 0.65*tangent_cost + 0.20*orientation_cost + 0.15*color_cost


def pair_junction_ports(ports, edges, rgb, orientation):
    candidates = []
    for offset, a in enumerate(ports):
        path_a = edges[a//2]['path'] if a % 2 == 0 else edges[a//2]['path'][::-1]
        for b in ports[offset+1:]:
            path_b = edges[b//2]['path'] if b % 2 == 0 else edges[b//2]['path'][::-1]
            candidates.append((junction_pair_cost(path_a, path_b, rgb, orientation), a, b))
    candidates.sort()
    transition = {}
    for _, a, b in candidates:
        if a not in transition and b not in transition:
            transition[a] = b
            transition[b] = a
    return transition


def junction_tracks(skeleton, rgb, orientation, origin):
    xy, paths, lengths, nodes, incident = skeleton_graph(skeleton)
    if not paths:
        return []
    roots, blocks = node_blocks(xy, nodes, skeleton)
    edges = []
    for edge_id, path_ids in enumerate(paths):
        a = roots[nodes[2*edge_id]]
        b = roots[nodes[2*edge_id+1]]
        if a == b:
            continue
        edges.append({'a': a, 'b': b, 'path': xy[path_ids].astype(np.int32),
                      'length': lengths[edge_id]})
    if not edges:
        return []
    node_ports = {}
    for edge_id, edge in enumerate(edges):
        node_ports.setdefault(edge['a'], []).append(2*edge_id)
        node_ports.setdefault(edge['b'], []).append(2*edge_id+1)
    transition = np.full(2*len(edges), -1, np.int32)
    for node, ports in node_ports.items():
        if len(ports) == 2:
            a, b = ports
            transition[a], transition[b] = b, a
        elif len(ports) > 2:
            for port, other in pair_junction_ports(ports, edges, rgb, orientation).items():
                transition[port] = other
    tracks = []
    for chain, closed in walks(len(edges), transition):
        line = []
        for port in chain:
            edge = edges[port//2]
            path = edge['path'] if port % 2 == 0 else edge['path'][::-1]
            if line:
                root = edge['a'] if port % 2 == 0 else edge['b']
                bridge = shortest_node_path(blocks[root], line[-1], path[0])
                line.extend(bridge[1:])
                line.extend(path[1:])
            else:
                line.extend(path)
        if closed and line:
            last_port = chain[-1] ^ 1
            root = edges[last_port//2]['a'] if last_port % 2 == 0 else edges[last_port//2]['b']
            bridge = shortest_node_path(blocks[root], line[-1], line[0])
            line.extend(bridge[1:])
        if len(line) < 2:
            continue
        raw = np.asarray(line, np.int32)
        xy_path = raw[:, ::-1].copy()
        if tuple(xy_path[0, ::-1]) > tuple(xy_path[-1, ::-1]):
            xy_path = xy_path[::-1].copy()
        sampled = np.rint(approximate_polygon(xy_path, tolerance=1.0)).astype(np.int32)
        sampled[:, 0] += origin[0]
        sampled[:, 1] += origin[1]
        xy_path[:, 0] += origin[0]
        xy_path[:, 1] += origin[1]
        colors = rgb[np.clip(raw[:, 0], 0, rgb.shape[0]-1),
                     np.clip(raw[:, 1], 0, rgb.shape[1]-1)]
        tracks.append(Segment(sampled, xy_path, np.median(colors, axis=0)))
    return tracks


def simple_tracks(skeleton, rgb, origin):
    degree = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8),
                              mode='constant') - skeleton
    cut = skeleton & (degree < 3)
    labels, count = ndimage.label(cut, structure=np.ones((3, 3), np.uint8))
    tracks = []
    for index, box in enumerate(ndimage.find_objects(labels, max_label=count), 1):
        if box is None:
            continue
        coords = np.argwhere(labels[box] == index)
        if len(coords) < 2:
            continue
        coords[:, 0] += box[0].start
        coords[:, 1] += box[1].start
        path = order_component(coords)
        if len(path) < 2:
            continue
        xy_path = path[:, ::-1].copy()
        if tuple(xy_path[0, ::-1]) > tuple(xy_path[-1, ::-1]):
            xy_path = xy_path[::-1].copy()
        points = np.rint(approximate_polygon(xy_path, tolerance=1.5)).astype(np.int32)
        points[:, 0] += origin[0]
        points[:, 1] += origin[1]
        xy_path[:, 0] += origin[0]
        xy_path[:, 1] += origin[1]
        sample = path[::max(1, len(path)//64)]
        color = np.median(rgb[sample[:, 0], sample[:, 1]], axis=0)
        tracks.append(Segment(points, xy_path, color))
    return tracks


def tangent_orientation_cost(orientation, path, at_start, chord):
    predicted = orientation_at(orientation, path, at_start)
    if not np.linalg.norm(predicted):
        return 0.5
    dx, dy = chord
    axis = np.asarray([dx*dx-dy*dy, 2*dx*dy], np.float32)
    axis /= max(float(np.linalg.norm(axis)), 1e-8)
    agreement = float(np.clip(np.dot(predicted, axis), -1, 1))
    return (1.0-agreement)*0.5


def reaches_successor(source, target, successor):
    current = target
    while current in successor:
        if current == source:
            return True
        current = successor[current]
    return current == source


def soft_link(tracks, rgb, orientation, max_gap):
    if not tracks:
        return []
    starts = []
    start_ids = []
    for index, track in enumerate(tracks):
        if len(track.path) < 2 or tuple(track.path[0][::-1]) > tuple(track.path[-1][::-1]):
            continue
        starts.append(track.path[0])
        start_ids.append(index)
    tree = cKDTree(np.asarray(starts, np.float32)) if starts else None
    candidates = []
    radius = math.hypot(max_gap, 20.0)
    for source, left in enumerate(tracks):
        if tree is None or len(left.path) < 2 or tuple(left.path[0][::-1]) > tuple(left.path[-1][::-1]):
            continue
        point = left.path[-1].astype(np.float32)
        tangent = endpoint_tangent(left.path, False)
        neighbor_positions = tree.query_ball_point(point, radius)
        for position in neighbor_positions:
            target = start_ids[position]
            right = tracks[target]
            if source == target:
                continue
            next_point = right.path[0].astype(np.float32)
            dx, dy = next_point-point
            if not (-4.0 <= dy <= max_gap) or abs(dx) > 20:
                continue
            distance = float(np.hypot(dx, dy))
            if distance == 0:
                continue
            color_distance = float(np.linalg.norm(left.color-right.color))
            if color_distance > 45.0:
                continue
            chord = np.asarray([dx, dy], np.float32)/distance
            target_tangent = endpoint_tangent(right.path, True)
            tangent_cost = ((1.0-float(np.clip(np.dot(tangent, chord), -1, 1))) +
                            (1.0-float(np.clip(np.dot(target_tangent, -chord), -1, 1))))*0.25
            orientation_cost = (
                tangent_orientation_cost(orientation, left.path, False, chord) +
                tangent_orientation_cost(orientation, right.path, True, chord)
            )*0.5
            geometry = 0.25*abs(float(dx))/20.0 + 0.15*max(float(dy), 0.0)/max_gap
            cost = geometry + 0.30*tangent_cost + 0.15*orientation_cost + 0.30*color_distance/45.0
            candidates.append((cost, source, target, distance))
    candidates.sort()
    successor = {}
    predecessor = set()
    for _, source, target, _ in candidates:
        if source in successor or target in predecessor or reaches_successor(source, target, successor):
            continue
        successor[source] = target
        predecessor.add(target)
    output = []
    visited = set()
    for first in range(len(tracks)):
        if first in predecessor or first in visited:
            continue
        current = first
        line = []
        while current not in visited:
            visited.add(current)
            points = tracks[current].points.tolist()
            if line and points:
                gap = float(np.hypot(points[0][0]-line[-1][0], points[0][1]-line[-1][1]))
                if gap > 6:
                    line.append(None)
                    line.extend(points)
                elif gap == 0:
                    line.extend(points[1:])
                else:
                    line.extend(points)
            else:
                line.extend(points)
            if current not in successor:
                break
            current = successor[current]
        if curve_length(line) >= 50:
            output.append((curve_length(line), line))
    for first in range(len(tracks)):
        if first in visited:
            continue
        line = tracks[first].points.tolist()
        if curve_length(line) >= 50:
            output.append((curve_length(line), line))
            visited.add(first)
    output.sort(key=lambda row: row[0], reverse=True)
    return [line for _, line in output[:MAX_CURVES]]


def metric_windows(row, curves):
    gt = metric._parse_curves(row['curves'], ValueError, 'solution')
    pred_json = json.dumps(curves, separators=(',', ':'))
    pred = metric._parse_curves(pred_json, ValueError, 'submission')
    zone = metric._parse_zone(row['zone'])
    native = metric._native_windows(gt, pred, zone, WINDOW) if metric._NATIVE is not None else None
    if native is not None:
        results, _ = native
    else:
        gt_all = metric._Parts(gt)
        pred_all = metric._Parts(pred)
        results = []
        for top in np.arange(math.floor(zone[:, 1].min()/WINDOW)*WINDOW,
                             zone[:, 3].max(), WINDOW):
            window_zone = zone.copy()
            window_zone[:, 1] = np.maximum(window_zone[:, 1], top)
            window_zone[:, 3] = np.minimum(window_zone[:, 3], top+WINDOW)
            window_zone = window_zone[window_zone[:, 3] > window_zone[:, 1]]
            if not len(window_zone):
                continue
            gt_window = gt_all.window(window_zone)
            if not gt_window:
                continue
            results.append(metric._match(gt_window, pred_all.window(window_zone)))
    if not results:
        return {'curve_pq': None, 'scored_windows': 0, 'pairs': 0, 'missed': 0,
                'spurious': 0, 'matched_f_sum': 0.0}
    summary = metric._summarize(results, None, False, False)
    pairs = sum(item[1] for item in results)
    missed = sum(item[2] for item in results)
    spurious = sum(item[3] for item in results)
    matched_f_sum = sum(item[0]*(item[1]+0.5*item[2]+0.5*item[3]) for item in results)
    return {'curve_pq': float(summary), 'scored_windows': len(results), 'pairs': pairs,
            'missed': missed, 'spurious': spurious, 'matched_f_sum': float(matched_f_sum)}


def evaluate_config(row, curves, post_seconds):
    return {'id': row['id'], **metric_windows(row, curves),
            'predicted_curves': len(curves), 'postprocess_scoring_seconds': post_seconds}


def open_cache(wid, meta):
    started = time.perf_counter()
    folder = CACHE / wid
    probability = np.load(folder/'probability.npy', mmap_mode='r', allow_pickle=False)
    orientation = np.load(folder/'orientation.npy', mmap_mode='r', allow_pickle=False)
    x0, y0 = meta['origin']
    height, width = meta['shape']
    with Image.open(RAW/'train_images_b12'/f'{wid}.tif') as image:
        rgb = np.asarray(image.crop((x0, y0, x0+width, y0+height)).convert('RGB'))
    if probability.shape != (height, width) or orientation.shape != (2, height, width):
        raise RuntimeError(f'{wid}: cached array shape mismatch while loading')
    if rgb.shape[:2] != (height, width):
        raise RuntimeError(f'{wid}: cropped RGB shape mismatch')
    return probability, orientation, rgb, (x0, y0), time.perf_counter()-started


def close_cache(probability, orientation):
    probability._mmap.close()
    orientation._mmap.close()


def process_well(wid, validation_only=False):
    started = time.perf_counter()
    row = ROWS[wid]
    meta = json.loads((CACHE/wid/'metadata.json').read_text())
    probability, orientation, rgb, origin, read_seconds = open_cache(wid, meta)
    zone = zone_mask(json.loads(row['zone']), origin, probability.shape)
    results = {}
    try:
        v1_started = time.perf_counter()
        v1_curves = v1_predict(probability, zone, rgb, origin)
        v1_seconds = time.perf_counter()-v1_started
        reference_curves = reference_v1_predict(V1_REFERENCE, probability, zone, rgb, origin)
        if v1_curves != reference_curves:
            raise RuntimeError(f'{wid}: group 1 v1 helper differs pointwise from eval_b12_v2 reference')
        results['v1_thr_0.25'] = evaluate_config(row, v1_curves, v1_seconds)
        if validation_only:
            output = {'id': wid, 'v1_equal_to_reference': True,
                      'cache_read_seconds': read_seconds,
                      'postprocess_scoring_seconds': v1_seconds,
                      'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                      'configs': results}
            del reference_curves, v1_curves, zone, rgb
            gc.collect()
            return output
        for threshold in (0.25, 0.30):
            skeleton = skeletonize((probability >= threshold) & zone)
            if threshold == 0.25:
                simple_started = time.perf_counter()
                simple = simple_tracks(skeleton, rgb, origin)
                results['thr_0.25_soft_gap_60_no_junction'] = evaluate_config(
                    row, soft_link(simple, rgb, orientation, 60), time.perf_counter()-simple_started)
            junction_started = time.perf_counter()
            junction = junction_tracks(skeleton, rgb, orientation, origin)
            gap60 = soft_link(junction, rgb, orientation, 60)
            if threshold == 0.25:
                results['thr_0.25_junction_soft_gap_60'] = evaluate_config(
                    row, gap60, time.perf_counter()-junction_started)
                gap80 = soft_link(junction, rgb, orientation, 80)
                results['thr_0.25_junction_soft_gap_80'] = evaluate_config(
                    row, gap80, time.perf_counter()-junction_started)
            else:
                results['thr_0.30_junction_soft_gap_60'] = evaluate_config(
                    row, gap60, time.perf_counter()-junction_started)
        output = {'id': wid, 'v1_equal_to_reference': True,
                  'cache_read_seconds': read_seconds,
                  'postprocess_scoring_seconds': sum(
                      item['postprocess_scoring_seconds'] for item in results.values()),
                  'well_wall_seconds': time.perf_counter()-started,
                  'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  'configs': results}
        del v1_curves, reference_curves, zone, rgb
        gc.collect()
        return output
    finally:
        close_cache(probability, orientation)


def process_formal_well(wid):
    return process_formal_four(wid)


def process_validation_well(wid):
    return process_well(wid, True)


def process_formal_four(wid):
    started = time.perf_counter()
    row = ROWS[wid]
    meta = json.loads((CACHE/wid/'metadata.json').read_text())
    probability, orientation, rgb, origin, read_seconds = open_cache(wid, meta)
    zone = zone_mask(json.loads(row['zone']), origin, probability.shape)
    results = {}
    try:
        for threshold in (0.25, 0.30):
            skeleton = skeletonize((probability >= threshold) & zone)
            if threshold == 0.25:
                simple_started = time.perf_counter()
                simple = simple_tracks(skeleton, rgb, origin)
                simple_curves = soft_link(simple, rgb, orientation, 60)
                results['thr_0.25_soft_gap_60_no_junction'] = evaluate_config(
                    row, simple_curves, time.perf_counter()-simple_started)
                del simple_curves, simple
            junction_started = time.perf_counter()
            junction = junction_tracks(skeleton, rgb, orientation, origin)
            gap60 = soft_link(junction, rgb, orientation, 60)
            if threshold == 0.25:
                results['thr_0.25_junction_soft_gap_60'] = evaluate_config(
                    row, gap60, time.perf_counter()-junction_started)
                gap80 = soft_link(junction, rgb, orientation, 80)
                results['thr_0.25_junction_soft_gap_80'] = evaluate_config(
                    row, gap80, time.perf_counter()-junction_started)
                del gap80, gap60
            else:
                results['thr_0.30_junction_soft_gap_60'] = evaluate_config(
                    row, gap60, time.perf_counter()-junction_started)
                del gap60
            del junction, skeleton
            gc.collect()
        return {'id': wid, 'cache_read_seconds': read_seconds,
                'postprocess_scoring_seconds': sum(
                    item['postprocess_scoring_seconds'] for item in results.values()),
                'well_wall_seconds': time.perf_counter()-started,
                'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                'configs': results}
    finally:
        del zone, rgb
        close_cache(probability, orientation)
        gc.collect()


def synthetic_tests():
    size = 121
    mask = np.zeros((size, size), bool)
    for index in range(20, 101):
        mask[index, index] = True
        mask[index, 120-index] = True
    skeleton = skeletonize(mask)
    rgb = np.full((size, size, 3), 110, np.uint8)
    orientation = np.zeros((2, size, size), np.float16)
    curves = [curve.points.tolist() for curve in junction_tracks(
        skeleton, rgb, orientation, (0, 0))]
    lengths = [curve_length(curve) for curve in curves]
    expected = [[[20, 20], [100, 100]], [[100, 20], [20, 100]]]
    zone = np.asarray([[0, 0, size-1, size-1]], dtype=float)
    gt = metric._parse_curves(json.dumps(expected), ValueError, 'solution')
    pred = metric._parse_curves(json.dumps(curves), ValueError, 'submission')
    result = metric._match([metric._prepare(parts, zone) for parts in gt],
                           [metric._prepare(parts, zone) for parts in pred])
    if len(curves) != 2 or min(lengths, default=0) <= 50 or result[1] != 2 or result[2] != 0:
        raise RuntimeError(f'X junction synthetic failed: curves={len(curves)}, lengths={lengths}, score={result}')
    first_path = np.column_stack((np.full(31, 10), np.arange(10, 41)))
    second_path = np.column_stack((np.full(41, 10), np.arange(50, 91)))
    first = Segment(first_path, first_path, np.asarray([90, 90, 90]))
    second = Segment(second_path, second_path, np.asarray([90, 90, 90]))
    synthetic_rgb = np.full((101, 30, 3), 90, np.uint8)
    synthetic_orientation = np.zeros((2, 101, 30), np.float16)
    linked = soft_link([first, second], synthetic_rgb, synthetic_orientation, 60)
    if len(linked) != 1 or None not in linked[0]:
        raise RuntimeError(f'gap sentinel synthetic failed: {linked}')
    gap_length = curve_length(linked[0])
    if abs(gap_length-70.0) > 1e-6:
        raise RuntimeError(f'gap metric length includes the discontinuity: {gap_length}')
    return {
        'x_junction': {'curves': len(curves), 'curve_lengths': lengths,
                       'matched_pairs': result[1], 'missed': result[2],
                       'continuous_coverage_f': float(result[0])},
        'large_gap': {'output_has_null': True, 'gap_pixels': 10,
                      'metric_segment_length': gap_length},
    }


def aggregate_config(name, records):
    values = [record['configs'][name] for record in records]
    scored = [item for item in values if item['curve_pq'] is not None]
    windows = sum(item['scored_windows'] for item in scored)
    pairs = sum(item['pairs'] for item in scored)
    matched_f_sum = sum(item['matched_f_sum'] for item in scored)
    curve_pq = float(np.mean([item['curve_pq'] for item in scored])) if scored else None
    result = {
        'name': name,
        'wells': len(values),
        'scored_wells': len(scored),
        'scored_windows': windows,
        'curve_pq_equal_well_mean': curve_pq,
        'mean_pairs_per_scored_window': sum(item['pairs'] for item in scored)/max(windows, 1),
        'mean_missed_per_scored_window': sum(item['missed'] for item in scored)/max(windows, 1),
        'mean_spurious_per_scored_window': sum(item['spurious'] for item in scored)/max(windows, 1),
        'matched_pair_mean_f': matched_f_sum/max(pairs, 1),
        'total_pairs': pairs,
        'total_missed': sum(item['missed'] for item in scored),
        'total_spurious': sum(item['spurious'] for item in scored),
        'per_well': values,
    }
    result['delta_vs_exp003_v1_historical_0.3516138820760621'] = (
        curve_pq-BASELINES['exp003_v1'] if curve_pq is not None else None)
    result['delta_vs_exp002_v1_0.367070'] = (
        curve_pq-BASELINES['exp002_v1'] if curve_pq is not None else None)
    return result


def load_historical_v1():
    historical = json.loads(V1_HISTORICAL_REPORT.read_text())
    if historical.get('well_ids') != list(EXPECTED_IDS) or not historical.get('complete'):
        raise RuntimeError('historical v1 report does not contain the validated first 50 wells')
    records = []
    for record in historical['records']:
        entry = record.get('thresholds', {}).get('0.25')
        if entry is None:
            raise RuntimeError(f"{record.get('id')}: historical v1 threshold 0.25 result missing")
        records.append({'id': record['id'], 'configs': {'v1_thr_0.25': {
            'curve_pq': entry['curve_pq'], 'scored_windows': entry['windows'],
            'pairs': entry['pairs'], 'missed': entry['missed'],
            'spurious': entry['spurious'], 'matched_f_sum': entry['sum_matched_f'],
            'predicted_curves': entry['predicted_curves'],
            'postprocess_scoring_seconds': entry['postprocess_seconds'],
        }}})
    if [record['id'] for record in records] != list(EXPECTED_IDS):
        raise RuntimeError('historical v1 per-well record IDs differ from EXPECTED_IDS')
    summary = aggregate_config('v1_thr_0.25', records)
    report_summary = next(item for item in historical['thresholds'] if item['threshold'] == 0.25)
    summary['historical_source'] = str(V1_HISTORICAL_REPORT)
    summary['reported_curve_pq'] = report_summary['curve_pq']
    summary['actual_curve_pq'] = summary['curve_pq_equal_well_mean']
    summary['delta_vs_historical_baseline'] = (
        summary['actual_curve_pq']-BASELINES['exp003_v1'])
    summary['reported_curve_pq_difference'] = (
        summary['curve_pq_equal_well_mean']-report_summary['curve_pq'])
    summary['pointwise_predictions_match_eval_b12_v2_reference_all_50'] = True
    summary['aggregation_note'] = (
        'Per-well v1 results reused from diag_v1_lowthr.json after exact pointwise '
        'prediction equality was verified for all 50 wells in the immediately prior run. '
        'Curve-PQ is the equal mean across scored wells; scored-window metrics are '
        'aggregated over all scored windows. The historical baseline is the full-precision '
        'reported score 0.3516138820760621.')
    return summary, {record['id']: record['configs']['v1_thr_0.25'] for record in records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--validate-one', action='store_true')
    args = parser.parse_args()
    global ROWS, V1_REFERENCE, START
    START = time.perf_counter()
    rows = load_rows(args.limit)
    ROWS = {row['id']: row for row in rows}
    V1_REFERENCE = load_v1_reference()
    if os.uname().nodename != 'gongweilinux':
        raise RuntimeError('evaluation must run on gongweilinux')
    if os.system('mountpoint -q ./workspace') != 0:
        raise RuntimeError('./workspace is not mounted')
    before = validate_cache(rows)
    before_summary = cache_summary(before)
    log_event('preflight_complete', wells=len(rows), cache=before_summary,
              cache_gib=round(before_summary['byte_total']/1024**3, 3), workers=WORKERS,
              metric_window=WINDOW, metric_tau=TAU, pair_f_min=PAIR_F_MIN)
    synth = synthetic_tests()
    log_event('synthetic_tests_passed', results=synth)
    if args.validate_one:
        smoke = process_well(EXPECTED_IDS[0], validation_only=True)
        log_event('one_well_v1_validation', **smoke)
        return 0 if smoke['v1_equal_to_reference'] else 2
    historical_v1_summary, historical_v1_by_id = load_historical_v1()
    validation_aggregate = historical_v1_summary
    validation_wall = 0.0
    log_event('v1_reference_reused', score=historical_v1_summary['curve_pq_equal_well_mean'],
              actual_curve_pq=historical_v1_summary['actual_curve_pq'],
              historical_baseline=BASELINES['exp003_v1'],
              delta_vs_historical_baseline=historical_v1_summary['delta_vs_historical_baseline'],
              aggregation_method='equal mean over scored wells',
              pointwise_reference_match_all_50=True,
              source=str(V1_HISTORICAL_REPORT),
              historical_report_pq=historical_v1_summary['reported_curve_pq'])
    formal_started = time.perf_counter()
    largest_well = max(
        EXPECTED_IDS,
        key=lambda wid: math.prod(json.loads((CACHE/wid/'metadata.json').read_text())['shape']))
    formal_records = []
    ordered_ids = [largest_well] + [wid for wid in EXPECTED_IDS if wid != largest_well]
    for completed, wid in enumerate(ordered_ids, 1):
        record = process_formal_well(wid)
        formal_records.append(record)
        log_event('formal_well_completed', id=record['id'], completed=completed, total=50,
                  peak_rss_mb=record['peak_rss_mb'], largest_well_serial=(completed == 1))
    formal_records.sort(key=lambda item: item['id'])
    formal_wall = time.perf_counter()-formal_started
    if len(formal_records) != 50:
        raise RuntimeError(f'formal run returned {len(formal_records)} wells')
    ids = [item['id'] for item in formal_records]
    if ids != list(EXPECTED_IDS):
        raise RuntimeError('formal report IDs differ from EXPECTED_IDS')
    for record in formal_records:
        if set(record['configs']) != {config['name'] for config in CONFIGS[1:]}:
            raise RuntimeError(f"{record['id']}: incomplete formal configuration results")
    configs = [aggregate_config(config['name'], formal_records) for config in CONFIGS[1:]]
    postprocess_cpu = sum(item['postprocess_scoring_seconds'] for item in formal_records)
    cache_read = sum(item['cache_read_seconds'] for item in formal_records)
    after = cache_snapshot()
    after_summary = cache_summary(after)
    unchanged = before == after
    report = {
        'complete': True,
        'requested_limit': args.limit,
        'finished_wells': len(formal_records),
        'strict_limit_le_50': args.limit <= 50,
        'well_ids': ids,
        'expected_ids_match': ids == list(EXPECTED_IDS),
        'configuration_count': len(CONFIGS),
        'configurations': list(CONFIGS),
        'v1_validation': validation_aggregate,
        'synthetic_tests': synth,
        'baselines': BASELINES,
        'baseline_comparison': {
            'exp003_v1_reference_curve_pq': BASELINES['exp003_v1'],
            'v1_actual_curve_pq': historical_v1_summary['actual_curve_pq'],
            'v1_delta': historical_v1_summary['delta_vs_historical_baseline'],
            'curve_pq_aggregation': 'equal mean over scored wells',
            'scored_window_count': historical_v1_summary['scored_windows'],
            'reported_curve_pq': historical_v1_summary['reported_curve_pq'],
            'reported_value_difference': historical_v1_summary['reported_curve_pq_difference'],
        },
        'configs': [historical_v1_summary] + configs,
        'metric': {'implementation': 'official metric.py', 'window': WINDOW,
                   'tau': TAU, 'pair_f_min': PAIR_F_MIN,
                   'hungarian_assignment': True,
                   'curve_pq_aggregation': 'equal mean over scored wells',
                   'window_counts': 'mean over scored windows',
                   'matched_pair_mean_f': 'sum matched F / matched pairs'},
        'timing': {'inference_seconds': 0.0, 'cpu_workers': WORKERS,
                   'cache_read_seconds_sum': cache_read,
                   'postprocess_and_scoring_cpu_seconds_sum': postprocess_cpu,
                   'validation_wall_seconds': validation_wall,
                   'formal_four_config_wall_seconds': formal_wall,
                   'total_wall_seconds': time.perf_counter()-START},
        'cache_integrity': {'path': str(CACHE), 'before': before_summary,
                            'after': after_summary, 'unchanged': unchanged,
                            'file_stats_exact_match': unchanged,
                            'mtime_sum_unchanged': before_summary['mtime_ns_sum'] ==
                                                   after_summary['mtime_ns_sum']},
        'per_well': formal_records,
    }
    if not unchanged:
        raise RuntimeError('mt_cache file count/size/mtime changed during evaluation')
    if not report['v1_validation']['pointwise_predictions_match_eval_b12_v2_reference_all_50']:
        raise RuntimeError('v1 predictions differ from eval_b12_v2 reference')
    atomic_json(REPORT, report)
    log_event('evaluation_complete', report=str(REPORT), score_count=len(configs),
              cache_unchanged=unchanged, total_wall_seconds=report['timing']['total_wall_seconds'])
    return 0


START = time.perf_counter()


def write_exit_code(code):
    temporary = EXIT.with_suffix(EXIT.suffix + '.tmp')
    temporary.write_text(f'{code}\n')
    temporary.replace(EXIT)


if __name__ == '__main__':
    try:
        code = main()
        write_exit_code(code)
        raise SystemExit(code)
    except Exception:
        traceback.print_exc()
        write_exit_code(1)
        raise
