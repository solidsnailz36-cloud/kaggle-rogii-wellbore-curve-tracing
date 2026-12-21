#!/usr/bin/env python3
"""Sweep graph-based post-processing on the first 50 sorted b12 wells."""

import argparse
import csv
import heapq
import json
import math
import multiprocessing as mp
import signal
import sys
import time
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

RAW = Path('./workspace/data')
EXP = Path('./workspace/work/exp002_multibatch')
CACHE = EXP / 'eval_b12_v2' / 'probability_cache'
REPORT = EXP / 'eval_b12_v3' / 'report_50.json'
THRESHOLDS = (.50, .58)
SPURS = (8, 14)
GAPS = (60, 100)
CONFIGS = tuple(product(THRESHOLDS, SPURS, GAPS))
WORKERS = 8
BASELINE = .367070
COS_LIMIT = math.sqrt(.5)
Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, str(RAW))
import metric


class Track(NamedTuple):
    xy: np.ndarray
    length: float


class Graph(NamedTuple):
    xy: np.ndarray
    paths: list
    lengths: list
    nodes: list
    incident: dict


def skeleton_graph(sk):
    """Compress maximal degree-two paths, keeping both ports of every edge."""
    padded = np.pad(sk, 1)
    width = padded.shape[1]
    flat = padded.ravel()
    pixels = np.flatnonzero(flat)
    neighbors = [[] for _ in pixels]
    for dy, dx in ((0, 1), (1, 0), (1, -1), (1, 1)):
        delta = dy * width + dx
        valid = flat[pixels + delta]
        if dy and dx:
            valid &= ~(flat[pixels + dy * width] | flat[pixels + dx])
        src = np.flatnonzero(valid)
        dst = np.searchsorted(pixels, pixels[src] + delta)
        cost = math.sqrt(2) if dy and dx else 1.
        for a, b in zip(src.tolist(), dst.tolist()):
            neighbors[a].append((b, cost))
            neighbors[b].append((a, cost))

    xy = np.column_stack((pixels % width - 1, pixels // width - 1)).astype(np.int32)
    degree = [len(adj) for adj in neighbors]
    visited = bytearray(len(pixels))
    paths, lengths, nodes, incident = [], [], [], {}

    def trace(start, nxt, length):
        path = [start]
        prev = start
        while nxt != start and degree[nxt] == 2:
            path.append(nxt)
            visited[nxt] = 1
            a, b = neighbors[nxt]
            prev, (nxt, step) = nxt, b if a[0] == prev else a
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
        for nxt, length in neighbors[start]:
            if (degree[nxt] == 2 and not visited[nxt]) or (degree[nxt] != 2 and start < nxt):
                trace(start, nxt, length)
    for start, count in enumerate(degree):
        if count == 2 and not visited[start]:
            visited[start] = 1
            trace(start, *neighbors[start][0])
    return Graph(xy, paths, lengths, nodes, incident)


def prune(graph, spur_len):
    incident = {node: set(ports) for node, ports in graph.incident.items()}
    while True:
        remove = set()
        for ports in incident.values():
            if len(ports) != 1:
                continue
            port, = ports
            chain, length = [], 0.
            while True:
                edge = port // 2
                chain.append(edge)
                length += graph.lengths[edge]
                other = port ^ 1
                dest = incident[graph.nodes[other]]
                if len(dest) != 2:
                    break
                port = next(p for p in dest if p != other)
            limit = 30 if len(dest) == 1 else spur_len
            if length < limit:
                remove.update(chain)
        if not remove:
            return incident
        for edge in remove:
            for port in (2 * edge, 2 * edge + 1):
                incident[graph.nodes[port]].remove(port)


def unit(vector):
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.where(norm > 0, norm, 1.)


def walks(count, transition):
    """Follow port-to-port transitions, starting with open tracks before rings."""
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


def endpoint_features(paths, rgb, exclude_tip=False):
    tips = np.asarray([path[0] for path in paths]).reshape(-1, 2)
    inside = np.asarray([path[-1] for path in paths]).reshape(-1, 2)
    counts = np.asarray([len(path) - exclude_tip for path in paths], dtype=int)
    points = np.concatenate([path[exclude_tip:] for path in paths])
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    colors = np.add.reduceat(rgb[points[:, 1], points[:, 0]], offsets, axis=0) / counts[:, None]
    return tips, unit(tips - inside), colors


def junction_costs(graph, rgb):
    junctions = {node: list(combinations(ports, 2)) for node, ports in graph.incident.items() if len(ports) > 2}
    if not junctions:
        return {}
    ports = sorted({p for pairs in junctions.values() for pair in pairs for p in pair})
    paths = [graph.paths[p // 2][:9] if p % 2 == 0 else graph.paths[p // 2][:-10:-1] for p in ports]
    _, tangents, colors = endpoint_features([graph.xy[path] for path in paths], rgb, exclude_tip=True)
    pairs = np.asarray([pair for pairs in junctions.values() for pair in pairs])
    a, b = np.searchsorted(ports, pairs).T
    angle = .5 * (1 + np.einsum('ij,ij->i', tangents[a], tangents[b]))
    color = .22 * np.minimum(np.linalg.norm(colors[a] - colors[b], axis=1) / 100, 1.)
    candidates = list(zip((angle + color).tolist(), *pairs.T.tolist()))
    out, offset = {}, 0
    for node, node_pairs in junctions.items():
        end = offset + len(node_pairs)
        out[node] = sorted(candidates[offset:end])
        offset = end
    return out


def tracks_from(graph, rgb, spur_len, junctions=None):
    if junctions is None:
        junctions = junction_costs(graph, rgb)
    incident = prune(graph, spur_len)
    transitions = np.full(len(graph.nodes), -2, dtype=np.int32)
    for node, ports in incident.items():
        if not ports:
            continue
        ports = sorted(ports)
        transitions[ports] = -1
        if len(ports) == 2:
            a, b = ports
            transitions[a], transitions[b] = b, a
        elif len(ports) > 2:
            for _, a, b in junctions[node]:
                if transitions[a] == -1 and transitions[b] == -1:
                    transitions[a], transitions[b] = b, a

    tracks = []
    for chain, _ in walks(len(graph.paths), transitions):
        parts = []
        for port in chain:
            path = graph.paths[port // 2]
            path = path if port % 2 == 0 else path[::-1]
            parts.append(path[1:] if parts else path)
        xy = graph.xy[parts[0] if len(parts) == 1 else np.concatenate(parts)]
        tracks.append(Track(xy, sum(graph.lengths[p // 2] for p in chain)))
    return tracks


def link_candidates(tracks, rgb):
    # Port 2*i is the first point of track i, and 2*i+1 is its last point.
    ports, nearby = [], []
    for i, (xy, _) in enumerate(tracks):
        if xy[0, 0] == xy[-1, 0] and xy[0, 1] == xy[-1, 1]:
            continue
        ports.extend((2 * i, 2 * i + 1))
        nearby.extend((xy[:9], xy[:-10:-1]))
    if not ports:
        return np.empty((0, 2), dtype=int), np.empty(0), np.empty(0)
    points, tangents, colors = endpoint_features(nearby, rgb)
    pairs = cKDTree(points).query_pairs(max(GAPS), output_type='ndarray')
    ports = np.asarray(ports)
    a, b = pairs.T
    different = ports[a] // 2 != ports[b] // 2
    a, b = a[different], b[different]
    delta = points[b] - points[a]
    distance = np.hypot(delta[:, 0], delta[:, 1])
    chord = unit(delta)
    ca = np.einsum('ij,ij->i', tangents[a], chord)
    cb = -np.einsum('ij,ij->i', tangents[b], chord)
    color = np.linalg.norm(colors[a] - colors[b], axis=1)
    keep = (distance > 0) & (ca >= COS_LIMIT - 1e-12) & (cb >= COS_LIMIT - 1e-12) & (color <= 45)
    angle = (np.arccos(np.clip(ca[keep], -1, 1)) + np.arccos(np.clip(cb[keep], -1, 1))) / (math.pi / 2)
    return np.column_stack((ports[a[keep]], ports[b[keep]])), distance[keep], .40 * angle + .25 * color[keep] / 45


def compact(xy):
    """Remove redundant vertices on straight runs without changing their geometry."""
    step = np.diff(xy, axis=0)
    if len(step) < 2:
        return xy
    return xy[np.r_[True, (step[1:] != step[:-1]).any(axis=1), True]]


def link(tracks, candidates, max_gap):
    pairs, distance, shape_cost = candidates
    eligible = distance <= max_gap
    pairs = pairs[eligible]
    cost = shape_cost[eligible] + .35 * distance[eligible] / max_gap
    transition = np.full(2 * len(tracks), -1, dtype=np.int32)
    for a, b in pairs[np.lexsort((pairs[:, 1], pairs[:, 0], cost))]:
        if transition[a] == -1 and transition[b] == -1:
            transition[a], transition[b] = b, a

    joined = []
    for chain, closed in walks(len(tracks), transition):
        length = sum(tracks[p // 2].length for p in chain)
        parts = [[]]
        for port in chain:
            xy = tracks[port // 2].xy
            if port % 2:
                xy = xy[::-1]
            if parts[-1]:
                dx, dy = xy[0] - parts[-1][-1][-1]
                gap = math.hypot(dx, dy)
                if gap > 6:
                    parts.append([])
                else:
                    length += gap
                    if not gap:
                        xy = xy[1:]
            parts[-1].append(xy)
        if closed:
            tip, start = parts[-1][-1][-1], parts[0][0][0]
            gap = math.hypot(*(tip - start))
            if 0 < gap <= 6:
                parts[-1].append(start[None, :])
                length += gap
        if length >= 50:
            joined.append((length, [part[0] if len(part) == 1 else np.concatenate(part) for part in parts]))
    return sorted(joined, key=lambda row: -row[0])


def dedupe(joined, origin):
    kept, index = [], []
    lower = np.empty((metric.MAX_CURVES, 2))
    upper = np.empty_like(lower)
    lengths = np.empty(metric.MAX_CURVES)
    origin = np.asarray(origin, dtype=np.int32)
    for length, parts in joined:
        parts = [compact(part) for part in parts]
        samples, _ = metric._sample_curve(parts)
        low, high = samples.min(axis=0), samples.max(axis=0)
        n = len(kept)
        overlap = (lengths[:n] > length) & ((high >= lower[:n]) & (low <= upper[:n])).all(axis=1)
        for i in np.flatnonzero(overlap):
            lo, hi, tree = lower[i], upper[i], index[i]
            inside = ((samples >= lo) & (samples <= hi)).all(axis=1)
            if 4 * inside.sum() < 3 * len(samples):
                continue
            dist, _ = tree.query(samples[inside], distance_upper_bound=4 + 1e-9)
            if 4 * np.isfinite(dist).sum() >= 3 * len(samples):
                break
        else:
            lengths[n], lower[n], upper[n] = length, low - 4, high + 4
            index.append(cKDTree(samples))
            kept.append([part + origin for part in parts])
            if len(kept) == metric.MAX_CURVES:
                break
    return kept


def load_inputs(wid, zone, meta):
    x0, y0 = origin = tuple(meta['origin'])
    h, w = meta['shape']
    prob = np.load(CACHE / f'{wid}.npy', mmap_mode='r')
    if prob.shape != (h, w):
        raise ValueError(f'{wid}: cached probability shape disagrees with metadata')
    with Image.open(RAW / 'train_images_b12' / f'{wid}.tif') as image:
        if x0 < 0 or y0 < 0 or x0 + w > image.width or y0 + h > image.height:
            raise ValueError(f'{wid}: cached origin and shape exceed the image')
        if (x0, y0, w, h) != (0, 0, image.width, image.height):
            image = image.crop((x0, y0, x0 + w, y0 + h))
        if image.mode == 'RGBA':
            rgb = np.asarray(image)[..., :3]
        else:
            rgb = np.asarray(image if image.mode == 'RGB' else image.convert('RGB'))
    mask = np.zeros(prob.shape, dtype=bool)
    for a, b, c, d in zone:
        left, right = max(0, math.ceil(a) - x0), min(w, math.floor(c) + 1 - x0)
        top, bottom = max(0, math.ceil(b) - y0), min(h, math.floor(d) + 1 - y0)
        if left < right and top < bottom:
            mask[top:bottom, left:right] = True
    return prob, origin, rgb, mask


def evaluate(gt, curves, zone):
    native = metric._native_windows(gt, curves, zone, metric.WINDOW) if metric._NATIVE is not None else None
    if native is None:
        truth = metric._Parts(gt)
        pred = metric._Parts(curves)
        results = []
        for y in range(math.floor(zone[:, 1].min() / metric.WINDOW) * metric.WINDOW,
                       math.ceil(zone[:, 3].max()), metric.WINDOW):
            clipped = zone.copy()
            clipped[:, 1] = np.maximum(clipped[:, 1], y)
            clipped[:, 3] = np.minimum(clipped[:, 3], y + metric.WINDOW)
            clipped = clipped[clipped[:, 3] > clipped[:, 1]]
            if len(clipped) and (g := truth.window(clipped)):
                results.append(metric._match(g, pred.window(clipped)))
        native = results, None
    results, weights = native
    score = metric._summarize(results, weights, False, False)
    pairs = missed = spurious = total_f = 0
    for pq, p, m, s in results:
        pairs += p
        missed += m
        spurious += s
        total_f += pq * (p + .5 * m + .5 * s)
    return score, len(results), pairs, missed, spurious, total_f


def worker(job):
    row, meta = job
    tick = time.perf_counter()
    zone = metric._parse_zone(row['zone'])
    gt = metric._parse_curves(row['curves'], ValueError, 'solution')
    prob, origin, rgb, zone_mask = load_inputs(row['id'], zone, meta)
    load_seconds = time.perf_counter() - tick
    out = []
    for threshold in THRESHOLDS:
        tick = time.perf_counter()
        mask = prob >= threshold
        mask &= zone_mask
        graph = skeleton_graph(skeletonize(mask))
        del mask
        junctions = junction_costs(graph, rgb)
        graph_seconds = time.perf_counter() - tick
        for spur_len in SPURS:
            tick = time.perf_counter()
            tracks = tracks_from(graph, rgb, spur_len, junctions)
            candidates = link_candidates(tracks, rgb)
            track_seconds = time.perf_counter() - tick
            for max_gap in GAPS:
                tick = time.perf_counter()
                predictions = dedupe(link(tracks, candidates, max_gap), origin)
                postprocess_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                scores = evaluate(gt, predictions, zone)
                score_seconds = time.perf_counter() - tick
                out.append((scores, (load_seconds / 8, graph_seconds / 4, track_seconds / 2,
                                     postprocess_seconds, score_seconds)))
        del graph
    return row['id'], out


def report_result(rows, records, seconds, workers):
    configs = []
    complete = len(records) == len(rows)
    for i, (threshold, spur_len, max_gap) in enumerate(CONFIGS):
        measurements = [records[wid][i] for wid in sorted(records)]
        scores = [m[0][0] for m in measurements if m[0][0] is not None]
        totals = np.asarray([m[0][1:] for m in measurements], dtype=float).reshape(-1, 5).sum(axis=0)
        windows, pairs, missed, spurious, pair_f_sum = totals
        pq = float(np.mean(scores)) if scores else None
        timing = np.asarray([m[1] for m in measurements], dtype=float).reshape(-1, 5).sum(axis=0)
        configs.append(dict(thr=threshold, spur_len=spur_len, max_gap=max_gap,
                            wells=len(measurements), scored_wells=len(scores), windows=int(windows),
                            curve_pq=pq, delta_vs_0_367070=pq - BASELINE if complete and len(rows) == 50 and scores else None,
                            mean_pairs_per_window=pairs / windows if windows else None,
                            mean_missed_per_window=missed / windows if windows else None,
                            mean_spurious_per_window=spurious / windows if windows else None,
                            matched_pair_mean_f=pair_f_sum / max(pairs, 1) if windows else None,
                            worker_seconds=float(timing.sum()),
                            worker_seconds_by_stage=dict(zip(('shared_load', 'shared_skeleton_graph', 'shared_tracks',
                                                              'postprocess', 'metric'), timing.tolist()))))
    return dict(complete=complete, requested_wells=len(rows), finished_wells=len(records),
                well_ids=[r['id'] for r in rows], finished_well_ids=sorted(records),
                workers=workers, end_to_end_wall_seconds=seconds, baseline_curve_pq=BASELINE,
                metric=dict(window=metric.WINDOW, tolerance=metric.TAU, pair_min_f=metric.PAIR_F_MIN),
                timing_basis='Sum of worker elapsed seconds; equal per-configuration shares of input, graph and track stages. '
                             'End-to-end wall time includes CSV reading, pool startup, work and teardown.', configs=configs)


class SweepTimeout(Exception):
    pass


def stop_sweep(signum, frame):
    raise SweepTimeout


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=int, choices=range(1, 9), help='run a small prefix and print its report')
    args = parser.parse_args()
    limit = args.sample or 50
    csv.field_size_limit(sys.maxsize)
    with (RAW / 'train_curves_b12.csv').open(newline='') as source:
        rows = heapq.nsmallest(limit, csv.DictReader(source), key=lambda row: row['id'])
    if len(rows) != limit or len({row['id'] for row in rows}) != limit:
        raise ValueError(f'expected {limit} distinct b12 well IDs')
    jobs = [(row, json.loads((CACHE / f"{row['id']}.json").read_text())) for row in rows]
    jobs.sort(key=lambda job: -math.prod(job[1]['shape']))

    workers = min(limit, WORKERS)
    records = {}
    pool = mp.get_context('fork').Pool(workers)
    signal.signal(signal.SIGTERM, stop_sweep)
    try:
        for wid, result in pool.imap_unordered(worker, jobs, chunksize=1):
            records[wid] = result
        pool.close()
    except SweepTimeout:
        pool.terminate()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()
    elapsed = time.perf_counter() - start
    result = report_result(rows, records, elapsed, workers)
    if not args.sample:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        temporary = REPORT.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(REPORT)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result['complete'] else 124


if __name__ == '__main__':
    sys.exit(main())
