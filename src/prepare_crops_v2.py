#!/usr/bin/env python3
"""Prepare resumable 768x768 crops from b01-b11 only."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_crops import bounds

SEED = 42
RAW = Path('./workspace/data')
OUT = Path('./workspace/work/crops_b01_b11')
SIZE = 768
CROPS_PER_WELL = 6
BATCHES = tuple(f'b{number:02d}' for number in range(1, 12))
FIELDS = ['part', 'id', 'crop_index', 'kind', 'profile', 'image', 'curve_mask',
          'zone_mask', 'x0', 'y0', 'positive_pixels', 'zone_pixels']
Image.MAX_IMAGE_PIXELS = None
csv.field_size_limit(sys.maxsize)


def box_at(x, y, width, height):
    left = min(max(0, x - SIZE // 2), max(0, width - SIZE))
    top = min(max(0, y - SIZE // 2), max(0, height - SIZE))
    return left, top, left + SIZE, top + SIZE


def crop_paths(part, well_id, index):
    prefix = f'{part}_{well_id}_{index:02d}'
    return {'image': f'images/{prefix}.jpg', 'curve_mask': f'curve_masks/{prefix}.png',
            'zone_mask': f'zone_masks/{prefix}.png'}


def source_rows(part):
    if part not in BATCHES:
        raise ValueError(f'unsupported source batch {part}')
    with (RAW / f'train_curves_{part}.csv').open(newline='') as handle:
        return sorted((row['id'], row['zone']) for row in csv.DictReader(handle))


def probe_texture(image, box):
    tile = image.crop(box).convert('L').resize((96, 96), Image.Resampling.BILINEAR)
    pixels = np.asarray(tile, dtype=np.int16)
    dx = np.abs(np.diff(pixels, axis=1))
    dy = np.abs(np.diff(pixels, axis=0))
    grid = max(float(np.quantile(dx.mean(axis=0), 0.95)),
               float(np.quantile(dy.mean(axis=1), 0.95)))
    detail = float(np.minimum(dx[:-1], dy[:, :-1]).mean())
    return grid, detail


def choose_boxes(image, foreground, zone, rectangles, rng):
    width, height = image.size
    ys, xs = np.nonzero(foreground)
    target_positives = 3 if len(xs) else 0
    chosen = {}

    def counts(box):
        left, top, right, bottom = box
        lo, hi = ys.searchsorted((top, bottom))
        columns = xs[lo:hi]
        positives = np.count_nonzero((columns >= left) & (columns < right))
        area = np.count_nonzero(zone[top:bottom, left:right])
        return positives, area

    if target_positives:
        for index in rng.sample(range(len(xs)), min(192, len(xs))):
            box = box_at(int(xs[index]), int(ys[index]), width, height)
            if box in chosen:
                continue
            if any(abs(box[0] - old[0]) + abs(box[1] - old[1]) < 160 for old in chosen):
                continue
            chosen[box] = ('positive', 'curve', *counts(box))
            if len(chosen) == target_positives:
                break

    candidates = {}
    for left, top, right, bottom in rectangles:
        cx, cy = (left + right) // 2, (top + bottom) // 2
        for x, y in ((left, cy), (right - 1, cy), (cx, top), (cx, bottom - 1), (cx, cy)):
            candidates[box_at(x, y, width, height)] = None
    for _ in range(72):
        left, top, right, bottom = rng.choice(rectangles)
        x, y = rng.randrange(left, right), rng.randrange(top, bottom)
        candidates[box_at(x, y, width, height)] = None
    ranked = []
    for box in candidates:
        if box in chosen:
            continue
        positives, area = counts(box)
        if area:
            ranked.append((positives / area, box, positives, area))
    ranked.sort()
    if not ranked and len(chosen) < CROPS_PER_WELL:
        raise ValueError('no additional crops overlap the annotated zone')

    if len(chosen) < target_positives:
        for _, box, positives, area in reversed(ranked):
            if positives:
                chosen[box] = ('positive', 'curve', positives, area)
            if len(chosen) == target_positives:
                break
    remaining = [item for item in ranked if item[1] not in chosen]
    pool = remaining[:max(18, len(remaining) // 4)]
    textures = {item[1]: probe_texture(image, item[1]) for item in pool}
    for profile in ('blank_track', 'grid_lines', 'scale_text'):
        available = [item for item in pool if item[1] not in chosen]
        if not available:
            break
        if profile == 'blank_track':
            rank = lambda item: (item[0], sum(textures[item[1]]))
        elif profile == 'grid_lines':
            rank = lambda item: (-textures[item[1]][0], item[0])
        else:
            rank = lambda item: (-textures[item[1]][1], item[0])
        _, box, positives, area = min(available, key=rank)
        kind = 'no_curve_hard' if positives == 0 else 'low_density_hard'
        chosen[box] = (kind, profile, positives, area)
    for _, box, positives, area in remaining:
        if len(chosen) >= CROPS_PER_WELL:
            break
        if box not in chosen:
            kind = 'no_curve_hard' if positives == 0 else 'low_density_hard'
            chosen[box] = (kind, 'low_density', positives, area)
    if len(chosen) != CROPS_PER_WELL:
        raise ValueError(f'found {len(chosen)} distinct crops, expected {CROPS_PER_WELL}')
    return chosen


def prepare_well(job):
    part, well_id, raw_zone = job
    if part not in BATCHES or not well_id or any(c not in '0123456789abcdef' for c in well_id):
        raise ValueError(f'invalid well {part}/{well_id}')
    with Image.open(RAW / f'train_images_{part}' / f'{well_id}.tif') as source:
        image = source.convert('RGB')
    with Image.open(RAW / f'train_masks_{part}' / f'{well_id}.png') as source:
        mask = np.asarray(source) > 0
    width, height = image.size
    if mask.shape != (height, width):
        raise ValueError(f'{part}/{well_id} image and mask dimensions differ')
    rectangles = [rect for raw in json.loads(raw_zone) if (rect := bounds(raw, width, height))]
    if not rectangles:
        raise ValueError(f'{part}/{well_id} has no valid labeled zone')
    zone = np.zeros((height, width), dtype=bool)
    for left, top, right, bottom in rectangles:
        zone[top:bottom, left:right] = True
    rng = random.Random(f'{SEED}:{part}:{well_id}')
    try:
        selected = choose_boxes(image, mask & zone, zone, rectangles, rng)
    except ValueError as error:
        raise ValueError(f'{part}/{well_id}: {error}') from error
    mask_image = Image.fromarray(mask)
    zone_image = Image.fromarray(zone)
    rows = []
    for index, (box, (kind, profile, positives, area)) in enumerate(selected.items()):
        paths = crop_paths(part, well_id, index)
        image.crop(box).save(OUT / paths['image'], quality=93, subsampling=0)
        mask_image.crop(box).save(OUT / paths['curve_mask'])
        zone_image.crop(box).save(OUT / paths['zone_mask'])
        rows.append(dict(part=part, id=well_id, crop_index=index, kind=kind, profile=profile,
                         **paths, x0=box[0], y0=box[1], positive_pixels=positives, zone_pixels=area))
    return rows


def write_index(path, indexed):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for key in sorted(indexed):
            writer.writerows(indexed[key])
    temporary.replace(path)


def read_index(path):
    indexed = {}
    if not path.exists():
        return indexed
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'unexpected index columns in {path}')
        for row in reader:
            part, well_id, index = row['part'], row['id'], int(row['crop_index'])
            if part not in BATCHES or not well_id or any(c not in '0123456789abcdef' for c in well_id):
                raise ValueError(f'unexpected well {part}/{well_id} in {path}')
            paths = crop_paths(part, well_id, index)
            if 0 <= index < CROPS_PER_WELL and all(row[key] == value and (OUT / value).is_file()
                                                   for key, value in paths.items()):
                indexed.setdefault((part, well_id), {})[index] = row
    return {key: [rows[i] for i in range(CROPS_PER_WELL)]
            for key, rows in indexed.items() if len(rows) == CROPS_PER_WELL}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wells-per-batch', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.wells_per_batch < 0 or args.workers < 1:
        parser.error('pass a nonnegative well limit and a positive worker count')
    if os.uname().nodename != 'gongweilinux' or subprocess.run(['mountpoint', '-q', './workspace']).returncode:
        raise SystemExit('requires gongweilinux with ./workspace mounted')
    for directory in ('images', 'curve_masks', 'zone_masks'):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    path = OUT / 'crops_index.csv'
    indexed = read_index(path)
    expected = set()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for part in BATCHES:
            rows = source_rows(part)
            if args.wells_per_batch:
                rows = rows[:args.wells_per_batch]
            expected.update((part, well_id) for well_id, _ in rows)
            jobs = [(part, well_id, zone) for well_id, zone in rows if (part, well_id) not in indexed]
            try:
                for number, result in enumerate(executor.map(prepare_well, jobs), start=1):
                    indexed[(part, result[0]['id'])] = result
                    if number % 100 == 0:
                        write_index(path, indexed)
                        print(f'{part} new_wells={number}/{len(jobs)} total_wells={len(indexed)}', flush=True)
            finally:
                write_index(path, indexed)
            print(f'{part} wells={len(rows)} new_wells={len(jobs)}', flush=True)
    if not args.wells_per_batch and set(indexed) != expected:
        raise ValueError('crop index contains wells outside the current batch CSVs')
    rows = [row for key in sorted(expected) for row in indexed[key]]
    kinds = Counter(row['kind'] for row in rows)
    summary = dict(seed=SEED, crop_size=[SIZE, SIZE], source_batches=list(BATCHES),
                   wells=len(expected), crops=len(rows), positive_crops=kinds['positive'],
                   negative_crops=len(rows) - kinds['positive'], crop_kinds=dict(kinds),
                   crops_by_batch=dict(Counter(row['part'] for row in rows)),
                   negative_profiles=dict(Counter(row['profile'] for row in rows if row['kind'] != 'positive')))
    if not args.wells_per_batch:
        summary_path = OUT / 'crop_summary.json'
        temporary = summary_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(summary, indent=2) + '\n')
        temporary.replace(summary_path)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()