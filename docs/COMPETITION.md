# AGENTS.md: ROGII Wellbore curves recognition

Guide for coding agents (and humans) working on this competition. Read it once before writing code.
Competition slug: `rogii-2-wellbore-curve-tracing`.

## The task in five lines

* Input: a scanned **well log**, one image per well (TIFF, ~1,100-1,700 px wide, up to >100,000 px tall).
* Output: the **curves traced as polylines**: `curves` = JSON list of curves, a curve = list of `[x, y]` points (`x` column, `y` row,
  origin top-left, source-image pixels). `null` inside a curve = a gap.
* Score: **Curve-PQ** (`metric.py`). One predicted curve must follow one annotated curve, within 4 px, **inside the evaluation zone**.
* Test: 1,000 wells, public 30 % / private 70 %. Submissions: `id,curves`, `.csv` or a `.zip` with one csv.
* The metric is local and cheap: score your own validation split with `metric.py` before every submission.

## Files (Kaggle mounts the data at `/kaggle/input/competitions/rogii-2-wellbore-curve-tracing/`)

```
train_images_b01 ... b12/<id>.tif    scans (RGBA: convert to RGB)
train_masks_b01 ... b12/<id>.png     0/1 masks of the annotated curves, same height and width as the scan
train_curves_b01 ... b12.csv         id, curves, zone        (the annotation as polylines)
train_manifest.csv                   id, part                (which batch a well is in)
test_images_01/, test_images_02/     1,000 test scans, no labels
sample_submission.csv                id, curves              (every test id, empty predictions)
metric.py, metric_native.rs          the competition metric and the source of its compiled kernel
```

Locate files without hard-coding paths:

```python
import os
def find(name, root="/kaggle/input"):
    for d, dirs, files in os.walk(root):
        if name in dirs or name in files: return os.path.join(d, name)
```

## What the annotation means (this matters for modelling)

* `zone` = rectangles `[x0, y0, x1, y1]` of the tracks in which annotators worked. **Only the zone is scored**, and labels are
  complete only there. Real curves outside the zone exist in the images but are not annotated.
* Annotators did not trace every curve in the zone either; that is accepted by the metric (a curve nobody annotated is not "missed"
  by you, but an extra curve inside the zone that matches nothing costs you as *spurious*).
* In `curves` a `null` marks a gap: the annotated line is not continuous there. Do not bridge gaps with straight lines in the
  training masks or your own post-processing unless you want the model to learn that.
* Masks are drawn from the polylines; they do not contain curve identity (no per-curve ids). Splitting a mask into curves is
  part of the task.

## Metric essentials

Per well: resample every curve at 1 px, keep the part inside the zone, match predicted and annotated curves one to one
(Hungarian, a pair counts if F >= 0.5, F from precision and recall within **4 px**),
`S = sum F / (pairs + 0.5 * missed + 0.5 * spurious)`. The score is computed in **windows of 1,600 rows** and averaged
(windows with at least one annotated curve), then over wells. Predictions outside the zone are ignored. A well missing from the
submission scores 0.

```python
import pandas as pd, metric                       # metric.py from the competition files
sol = pd.read_csv(find("train_curves_b12.csv"), dtype={"id": str}); sol["Usage"] = "Public"
print(metric.score(sol, submission_df, "id"))                 # default: windows of 1600 rows, all cores
per_well = metric.score_per_well(sol, submission_df, "id")    # a dict id -> score (None = nothing to score)
```

`metric.py` uses a compiled kernel on Linux x86_64 (all wells in tens of seconds); elsewhere it falls back to pure Python
(same numbers, a few minutes). Errors it raises about a submission are written for you to read: fix what they say.

**What the loss is made of:** in our experiments almost all of the lost score is *fragmentation* (one curve cut in pieces, or a
curve covered by several predicted pieces) and *merging* (one predicted curve covering several annotated ones), not pixel
accuracy. Good pixel-level segmentation is necessary but not enough: work on turning the pixel map into separate curves.

## Submission format and limits

```
id,curves
003bf3a0,"[[[293,252],[307,255],null,[310,253],[319,254]],[[120,300],[121,420]]]"
006edb3a,[]
```

* Every id of `sample_submission.csv`, once. Unknown or duplicate ids are rejected.
* At most **300 curves** per well, 5,000,000 points per well, coordinates up to 1,000,000, one curve up to 2,000,000 px long.
* Use **whole numbers** for coordinates and `separators=(",", ":")` in `json.dumps`; upload a **zip** (`submission.csv.zip` with
  one `submission.csv` inside). A full submission is hundreds of MB as plain csv.
* Rows are big (up to a few MB). Do not write a well as several rows.

```python
import json, zipfile
rows = pd.DataFrame({"id": ids, "curves": [json.dumps(curves_by_id.get(i, []), separators=(",", ":")) for i in ids]})
with zipfile.ZipFile("submission.csv.zip", "w", zipfile.ZIP_DEFLATED) as z: z.writestr("submission.csv", rows.to_csv(index=False))
```

From the command line: `kaggle competitions submit -c rogii-2-wellbore-curve-tracing -f submission.csv.zip -m "message"`.

## Working with the images

* One image can be 500 MB as an RGB array. Set `Image.MAX_IMAGE_PIXELS = None`, open **one image at a time**, convert to RGB, and
  process in tiles (the baseline uses 1,024 px tiles with 32 px overlap) or in row windows.
* Pixel origin is top-left; polyline `y` is the row. The metric matches in 1,600-row windows, so a curve that you return as
  consecutive pieces still scores window by window.
* Scans differ a lot (paper, colours, grids, number of tracks). Do not tune only on one batch; use several for training and keep
  batch 12 for validation.

## Baselines and what we know works

* Two end-to-end notebooks (data -> crops -> U-Net -> skeleton and curve linking -> local score -> `submission.csv.zip`),
  one for one GPU and one for two GPUs; see the competition's Code tab. About 0.42 public from one training batch.
* More training batches help clearly; the first thing to try is training on all batches except 12.
* Linking pieces of a skeleton into curves (similar x, similar colour, further down) is where the baseline gains most;
  junction handling and splitting merged curves are open problems.

Gotchas we hit while building it (so that you do not):

1. **Call `model.eval()` before predicting.** Forgetting it halves the score (BatchNorm uses batch statistics).
2. In a notebook, start worker processes (`multiprocessing.Pool`) **before** the main process touches CUDA; a CUDA context does
   not survive `fork`. Keep the GPU in the main process, give the workers the CPU work (skeletons, linking).
3. A failed well must still be written (as `[]`), not skipped silently.
4. Count your curves: more than 300 in a well is an error. Merge or drop the shortest.
5. Check the submission with `metric.score_per_well` on a validation split before uploading.

## Conduct and rules (the Rules page has the binding text)

* **No hand-labelling of the test set, no outsourcing of labelling, no labels from anywhere but a model.** Self-training on the test images is allowed.
* The data are for **non-commercial use only** (this competition and the Kaggle forums, academic research and education), and must not be redistributed.
* Winners hand their code to the organisers (publishing is not required), and it must **reproduce the winning submission completely**: data preparation, training, inference and post-processing, fixed seeds, the environment. Keep your pipeline reproducible from the start.
* Follow the Rules page for external data, team size and submission limits (5 submissions per day, 2 final submissions, teams up to 5).
* Do not try to recover or guess the hidden test annotation (for example by probing the leaderboard systematically).
