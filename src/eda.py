#!/usr/bin/env python3
"""Inspect complete b01/b12 TIFFs, labels, zones, and 20 b01 masks."""
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 42
RAW = Path('./workspace/data')
OUT = Path('./project/logs/eda_summary.txt')
Image.MAX_IMAGE_PIXELS = None
csv.field_size_limit(sys.maxsize)


def stats(values):
    return dict(zip(['min', 'p50', 'p90', 'max'], map(float, np.percentile(values, [0, 50, 90, 100])))) if len(values) else None


def main():
    if os.uname().nodename != 'gongweilinux' or os.system('mountpoint -q ./workspace'):
        raise RuntimeError('wrong host or unmounted data disk')
    with (RAW / 'train_manifest.csv').open(newline='') as handle:
        manifest = list(csv.DictReader(handle))
    summary = {'seed': SEED, 'data_root': str(RAW), 'batches': dict(sorted(Counter(row['part'] for row in manifest).items()))}
    all_rows = {}
    for batch in ['b01', 'b12']:
        ids = sorted(row['id'] for row in manifest if row['part'] == batch)
        dimensions, modes, sizes, failures = {}, Counter(), [], []
        for index, well_id in enumerate(ids, 1):
            path = RAW / f'train_images_{batch}' / f'{well_id}.tif'
            try:
                if path.stat().st_size == 0:
                    raise ValueError('zero-byte TIFF')
                with Image.open(path) as image:
                    image.load()
                    dimensions[well_id] = image.size
                    modes[image.mode] += 1
                sizes.append(path.stat().st_size)
            except Exception as error:
                failures.append({'id': well_id, 'error': repr(error)})
            if index % 100 == 0:
                print(f'EDA decoded {batch} {index}/{len(ids)}', flush=True)
        with (RAW / f'train_curves_{batch}.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        all_rows[batch] = rows
        curve_counts, zone_counts = [], []
        null_curves, total_curves, negative_x, outside = 0, 0, 0, 0
        for row in rows:
            curves, zones = json.loads(row['curves']), json.loads(row['zone'])
            curve_counts.append(len(curves))
            zone_counts.append(len(zones))
            total_curves += len(curves)
            null_curves += sum(None in curve for curve in curves)
            negative_x += sum(rect[0] < 0 for rect in zones)
            if row['id'] in dimensions:
                width, height = dimensions[row['id']]
                outside += any(x0 < 0 or y0 < 0 or x1 > width or y1 > height for x0, y0, x1, y1 in zones)
        summary[batch] = {'expected_images': len(ids), 'decoded_images': len(dimensions), 'image_bytes': sum(sizes), 'failures': failures, 'width': stats([size[0] for size in dimensions.values()]), 'height': stats([size[1] for size in dimensions.values()]), 'modes': dict(modes), 'curves_per_well': stats(curve_counts), 'curves_total': total_curves, 'curves_with_null': null_curves, 'null_curve_ratio': null_curves / total_curves, 'zone_rectangles': stats(zone_counts), 'negative_x0_rectangles': negative_x, 'wells_with_zone_outside_image': outside}
    def neighborhood_label(mask, x, y, radius=2):
        x, y = int(round(x)), int(round(y))
        left, right = max(0, x - radius), min(mask.shape[1], x + radius + 1)
        top, bottom = max(0, y - radius), min(mask.shape[0], y + radius + 1)
        values = mask[top:bottom, left:right]
        values = values[values > 0]
        if values.size == 0:
            return None
        labels, counts = np.unique(values, return_counts=True)
        return int(labels[np.argmax(counts)])

    samples = random.Random(SEED).sample(all_rows['b01'], 20)
    pixel_values, fractions, widths, gap_coverages, curve_agreements = set(), [], [], [], []
    inferred_labels = Counter()
    tested_gaps = 0
    for row in samples:
        with Image.open(RAW / 'train_masks_b01' / f"{row['id']}.png") as image:
            mask = np.asarray(image)
        pixel_values.update(map(int, np.unique(mask)))
        positive = mask > 0
        fractions.append(float(positive.mean()))
        total_length = 0.0
        for curve in json.loads(row['curves']):
            points = [point for point in curve if point is not None]
            sampled = points[::max(1, len(points) // 200)]
            labels = [
                label for x, y in sampled
                if (label := neighborhood_label(mask, x, y)) is not None
            ]
            if labels:
                values, counts = np.unique(labels, return_counts=True)
                curve_label = int(values[np.argmax(counts)])
                inferred_labels[curve_label] += 1
                curve_agreements.append(float(np.mean(np.asarray(labels) == curve_label)))
            else:
                curve_label = None
            current = []
            for point in curve + [None]:
                if point is None:
                    if len(current) > 1:
                        coords = np.asarray(current, dtype=float)
                        total_length += float(np.linalg.norm(np.diff(coords, axis=0), axis=1).sum())
                    current = []
                else:
                    current.append(point)
            if curve_label is None:
                continue
            for index, point in enumerate(curve):
                if point is not None or index == 0 or index == len(curve) - 1:
                    continue
                left, right = curve[index - 1], curve[index + 1]
                if left is None or right is None or np.linalg.norm(np.subtract(right, left)) < 12:
                    continue
                interpolation = np.linspace(left, right, 25)[5:-5]
                gap_labels = [
                    label for x, y in interpolation
                    if (label := neighborhood_label(mask, x, y)) is not None
                ]
                if gap_labels:
                    gap_coverages.append(float(np.mean(np.asarray(gap_labels) == curve_label)))
                    tested_gaps += 1
        if total_length > 0:
            widths.append(float(positive.sum()) / total_length)
    summary['mask_sample'] = {
        'count': len(samples),
        'ids': [row['id'] for row in samples],
        'raw_values': sorted(pixel_values),
        'encoding': 'L-mode categorical curve IDs with 0 as background',
        'positive_fraction': stats(fractions),
        'width_estimate_area_over_polyline_length_px': stats(widths),
        'inferred_curve_label_histogram': dict(sorted(inferred_labels.items())),
        'within_curve_modal_label_agreement': stats(curve_agreements),
        'null_gaps_tested': tested_gaps,
        'same_inferred_label_near_interpolated_gap': stats(gap_coverages),
        'interpretation': 'training foreground merges all mask values greater than zero; inferred label probes use local majority labels and may be affected by overlapping curves',
    }
    OUT.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    if any(summary[batch]['failures'] for batch in ['b01', 'b12']):
        raise RuntimeError('TIFF decode failures found, see EDA summary')


if __name__ == '__main__':
    main()
