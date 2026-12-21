#!/usr/bin/env python3
"""Generate 14 positive and 2 lowest-density zone-centered crops per b01 well."""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 42
RAW = Path('./workspace/data')
OUT = Path('./workspace/work/crops_b01')
SIZE = 512
Image.MAX_IMAGE_PIXELS = None
csv.field_size_limit(sys.maxsize)
FIELDS = ['id', 'part', 'crop_index', 'kind', 'image', 'curve_mask', 'zone_mask', 'x0', 'y0', 'positive_pixels', 'zone_pixels']


def bounds(rect, width, height):
    x0, y0, x1, y1 = rect
    x0, y0 = max(0, int(np.ceil(x0))), max(0, int(np.ceil(y0)))
    x1, y1 = min(width, int(np.floor(x1)) + 1), min(height, int(np.floor(y1)) + 1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def zone_crop(rectangles, box):
    left, top, _, _ = box
    result = np.zeros((SIZE, SIZE), np.uint8)
    for x0, y0, x1, y1 in rectangles:
        a, b = max(x0, left) - left, max(y0, top) - top
        c, d = min(x1, left + SIZE) - left, min(y1, top + SIZE) - top
        if c > a and d > b:
            result[b:d, a:c] = 1
    return result


def evaluate_center(mask, rectangles, x, y):
    box = (x - SIZE // 2, y - SIZE // 2, x + SIZE // 2, y + SIZE // 2)
    zone = zone_crop(rectangles, box)
    curve = (np.asarray(mask.crop(box)) > 0).astype(np.uint8)
    positives = int(np.count_nonzero(curve & zone))
    return box, curve, zone, positives


def choose_crops(mask, rectangles, rng):
    candidates = []
    used = set()
    mask_array = np.asarray(mask)
    for _ in range(14):
        chosen = None
        for attempt in range(600):
            x0, y0, x1, y1 = rng.choice(rectangles)
            y = rng.randrange(y0, y1)
            xs = np.flatnonzero(mask_array[y, x0:x1])
            if not len(xs):
                continue
            x = int(xs[rng.randrange(len(xs))]) + x0
            if (x, y) in used:
                continue
            chosen = (x, y)
            break
        if chosen is None:
            raise RuntimeError('could not find a positive pixel inside zone')
        used.add(chosen)
        candidates.append((*chosen, 'positive'))
    negative_pool = []
    for _ in range(180):
        x0, y0, x1, y1 = rng.choice(rectangles)
        x, y = rng.randrange(x0, x1), rng.randrange(y0, y1)
        if (x, y) in used:
            continue
        _, _, zone, positives = evaluate_center(mask, rectangles, x, y)
        density = positives / max(1, int(zone.sum()))
        negative_pool.append((density, positives, x, y))
    negative_pool.sort()
    for _, _, x, y in negative_pool:
        if (x, y) not in used:
            candidates.append((x, y, 'low_density'))
            used.add((x, y))
        if len(candidates) == 16:
            break
    if len(candidates) != 16:
        raise RuntimeError('could not sample 16 distinct crops')
    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wells', type=int, default=0)
    args = parser.parse_args()
    if os.uname().nodename != 'gongweilinux' or os.system('mountpoint -q ./workspace'):
        raise RuntimeError('wrong execution host or ./workspace is not mounted')
    OUT.mkdir(parents=True, exist_ok=True)
    for directory in ['images', 'curve_masks', 'zone_masks']:
        (OUT / directory).mkdir(exist_ok=True)
    with (RAW / 'train_curves_b01.csv').open(newline='') as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row['id'])
    if args.wells:
        rows = rows[:args.wells]
    index_path = OUT / 'crops_index.csv'
    existing = {}
    if index_path.exists():
        with index_path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                if all((OUT / row[key]).is_file() for key in ['image', 'curve_mask', 'zone_mask']):
                    existing[(row['id'], int(row['crop_index']))] = row
    for number, row in enumerate(rows, 1):
        well_id = row['id']
        if all((well_id, index) in existing for index in range(16)):
            continue
        with Image.open(RAW / 'train_images_b01' / f'{well_id}.tif') as source:
            rgb = source.convert('RGB')
        with Image.open(RAW / 'train_masks_b01' / f'{well_id}.png') as source:
            mask = source.convert('L')
        width, height = rgb.size
        if mask.size != rgb.size:
            raise ValueError(f'{well_id} image/mask dimensions differ')
        rectangles = [value for rect in json.loads(row['zone']) if (value := bounds(rect, width, height))]
        if not rectangles:
            raise ValueError(f'{well_id} has no valid zone')
        rng = random.Random(SEED + int(well_id, 16))
        centers = choose_crops(mask, rectangles, rng)
        for index, (x, y, kind) in enumerate(centers):
            box, curve, zone, positives = evaluate_center(mask, rectangles, x, y)
            names = {'image': f'images/{well_id}_{index:02d}.jpg', 'curve_mask': f'curve_masks/{well_id}_{index:02d}.png', 'zone_mask': f'zone_masks/{well_id}_{index:02d}.png'}
            rgb.crop(box).save(OUT / names['image'], quality=95, subsampling=0)
            Image.fromarray(curve).save(OUT / names['curve_mask'])
            Image.fromarray(zone).save(OUT / names['zone_mask'])
            existing[(well_id, index)] = {'id': well_id, 'part': 'b01', 'crop_index': index, 'kind': kind, **names, 'x0': box[0], 'y0': box[1], 'positive_pixels': positives, 'zone_pixels': int(zone.sum())}
        rgb.close()
        mask.close()
        temp = index_path.with_suffix('.tmp')
        with temp.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(existing[key] for key in sorted(existing))
        temp.replace(index_path)
        if number % 10 == 0 or number == len(rows):
            print(f'prepared wells={number}/{len(rows)} crops={len(existing)}', flush=True)
    print(f'finished crops={len(existing)} seed={SEED}', flush=True)


if __name__ == '__main__':
    main()
