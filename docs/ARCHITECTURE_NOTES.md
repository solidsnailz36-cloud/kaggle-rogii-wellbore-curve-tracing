# Multi-Stage Architecture & Engineering Design Notes

This document distills the reusable architectural patterns, loss designs, optimization formulations, and validation/resource protocols developed during **Kaggle ROGII 2 - Wellbore Curve Tracing**.

---

## 1. Two Paradigms Compared

| Dimension | Legacy Pipeline (`P4f → P6c-v2`, Best Local `0.8114`) | Next-Gen Paradigm (`R1`, Oracle `0.9710 / 16+ 0.9924`) |
| :--- | :--- | :--- |
| **Frontend Output** | Dense 2D foreground probability + 2D orientation $(\cos 2\theta, \sin 2\theta)$ + 8D discriminative embedding | `Q = 64` independent instance query masks per `768`-px sliding window (`1/4` scale) |
| **Crossing Handling** | Single binary foreground collapses crossing curves; relies on skeleton splitting + junction heads + pairwise re-linking | Crossing curves live in **separate instance channels** natively—no skeletonization, no node welding |
| **Global Assembly** | Atomic segments → chain condensation → 70-dim GBDT/CNN edge scorer → HiGHS 2-Port MILP → Stage-3 track GBDT | 50% overlap sliding windows (`stride = 384`) → Hungarian bipartite matching → per-instance ordered curve extraction |
| **Non-Dense Wells (`OOF26`)** | Strong (`0.8203`) | Ceiling `0.9576` |
| **Dense `16+` Wells (`OOF26`)** | Structurally capped (`0.5482`; `84.3%` post-compression mixed nodes) | Ceiling **`0.9924`** |

---

## 2. Reusable Modeling Components (Legacy Track-Graph Pipeline)

### A. Multi-Task Dense Frontend (`exp005` / `exp006` / `exp009` / `Swin-v2`)
- **Backbones**: `ConvNeXt-Small` / `ConvNeXt-Base 384` (with full-resolution stem skip to preserve thin adjacent traces) + `Swin` diversity for ensemble logit/embedding fusion.
- **Track-Relative Positional Channel**: Appending normalized horizontal coordinate $(x - x_0)/(x_1 - x_0)$ within each evaluation zone suppresses false positives on track borders and vertical gridlines.
- **Loss Formulation**:
  - **Focal-Tversky + soft clDice**: Prevents thin-line breaks without over-dilating dense parallel traces.
  - **Undirected Orientation Field $(\cos 2\theta, \sin 2\theta)$**: Double-angle encoding removes $\pm 180^\circ$ sign ambiguity so traces maintain tangent continuity across crossings (achieved `0.997` median cosine accuracy).
  - **8D Discriminative Instance Embedding**: Pulls pixels of the same curve together and pushes different curves apart; critical bug fix—restrict intra/inter clustering mask strictly to foreground curve pixels (including background inside the zone causes embedding collapse).
  - **EMA + BN Buffer Sync**: Exponential Moving Average weights with synchronized BatchNorm buffers consistently stabilized validation loss.

### B. 3-Level Track-Graph + Exact HiGHS 2-Port MILP (`P4f` / `P6c-v2`)
1. **Safe Chain Condensation**: Collapse unambiguous 1-to-1 chains while deferring ambiguous crossings to the global solver (keeping track count in the `~1.5k` sweet spot avoids both early-welding corruption and Top-K edge starvation).
2. **2-Port Discrete Optimization**: Model each track as two ports (top/bottom) and solve maximum-weight matching with `scipy` HiGHS MILP under degree-1 port constraints. This guarantees global topological consistency across dense crossings and cut `spurious/win` by `51.1%` vs greedy/2-stage baselines.
3. **Aligned Stage-3 Track-Level Keep/Drop GBDT**: Train a track-level classifier strictly on the **same solver threshold distribution** used at inference to eliminate duplicate/background ghost tracks (achieved `OOF26 AP = 0.8637 / AUC = 0.9625`).

### C. Visual Pairwise Verification (`Super Pairwise V2 / V2.5`)
- Extracting `27`-channel 3-view `64×64` raw-image patches around candidate gap endpoints (source view, target view, corridor bridge view) with a ResNet34 verifier lifted strict edge AP by `+41.4%` (`0.3446 -> 0.4875`, up to `0.6610` in V2.5)—a strong reusable pattern whenever graph nodes are pure.

---

## 3. Strict Validation & Anti-Leakage Protocol

1. **Well-Level Isolation (`split.json`)**: All crops, synthetic background bases, graph edge classifiers, and calibration thresholds are fit strictly on `train153` with **zero well overlap** against frozen `OOF26`, unseen `val40`, and `test1000`.
2. **Multi-Metric Promotion Gate**: Never promote a model on a small dev set (`dev10`) alone. Require joint confirmation on:
   - Paired `OOF26` gain (`>= +0.005`),
   - `16+` dense-well slice improvement,
   - Zero per-well catastrophic collapse (`0`崩井).
3. **Proof of Generalization**: Our submitted `P5b` model achieved **Private LB `0.7882` vs Public LB `0.7741` (`+0.0141`)**, closely matching unseen `val40 = 0.7819`.

---

## 4. Systems & Resource Engineering

- **Three-Tier Fast Iteration**: `3`-minute single-batch overfit & sample health check → `10`-well / `4`-hard-well fast screen (`2–5 min`) → frozen `OOF26` paired decision → full `all50` / `val40` confirmation.
- **Memory-Safe Parallelism**: Per-well multiprocessing (`6–10` CPU workers locally, up to `96` cores via Slurm on HPC) with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` inside each worker, paired with a `50ms` process-tree RSS guard to eliminate OOM stalls on large `35k`-node wells.
- **No Unbounded Dense Caches**: Decouple frontend inference from backend graph sweeps via compact sparse feature/graph packs (`<500 MB` for 180+ wells instead of `50+ GB` dense float maps).
