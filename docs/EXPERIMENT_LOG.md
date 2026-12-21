# Experiment & Architecture Evolution Log (P0 – R1)

This document summarizes the complete quantitative trajectory of our **ROGII 2 - Wellbore Curve Tracing** solution—from initial semantic segmentation baselines (`0.2798`) through global MILP track-graph optimization (`0.8114` local / `0.7882` Private LB) to the final paradigm-shift discovery of skeleton-free instance-native modeling (`0.9924` Oracle on `16+` dense wells).

---

## 1. End-to-End Quantitative Progression

| Stage | Core Technical Change | `dev10` | `val40` | `all50` | Frozen `OOF26` | `16+` Dense | Public LB | Private LB | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **exp001** | ResNet34 U-Net (`b01` 500 wells, 512 crop) | — | — | `0.2798` | — | — | — | — | Initial end-to-end segmentation baseline (`b12` full 415 wells = `0.3001`). |
| **exp002 + v1** | ConvNeXt-Small U-Net (`b01–b11`, 33k 768 crops) + binary skeleton heuristic | `0.3984` | — | `0.3671` | — | — | — | — | Binary threshold post-processing saturated; `94.8%` of spurious curves were fragmented segments (`<=4px` from GT). |
| **exp003 + v2** | Multi-task (`centerline + 2D orientation + 4D emb`) + orientation soft linking | — | — | `0.3855` | — | — | — | — | Orientation field double-angle cosine median reached `0.9970`; confirmed soft orientation cost works (`+0.0184`). |
| **P0.5 Oracle** | Disentangled frontend signal ceiling vs backend extraction loss | `0.9483` | — | `0.9419` | — | — | — | — | Proved `v1` heuristic (`deg>=3` deletion + polygon approx) destroyed `22–30%` recall; frontend signal was strong enough to justify global graph optimization. |
| **P3d②** | Depth-axis MOT + appearance/orientation linking | — | — | `0.6182` | — | — | — | — | Major jump (`+0.2327`) over heuristic skeleton linking; still limited by local greedy assignment at crossings. |
| **P4a** | Pure atomic segments + HiGHS 2-Port MILP global solver | — | `0.6901` | `0.6951` | — | — | — | — | Formulating continuity & crossing conflict as exact 2-Port MILP delivered `+0.0770` over greedy tracking. |
| **P4c** | Hierarchical 2-stage HiGHS solver + head-wise affinity | `0.7711` | `0.7016` | `0.7155` | — | — | — | — | First break above `0.70` on unseen `val40` (`50/50` provably optimal, median `0.029s`). Exposed `dev10` hyperparameter overfitting (`0.7711` vs `0.7016`). |
| **P4f** | **3-level Track-Graph + exact HiGHS + aligned Stage-3 GBDT keep/drop** | `0.8079` | `0.7617` | `0.7709` | `0.6790` | `0.6535` *(all50)* | — | — | Huge leap (`+0.0554` on `all50`, `+0.0600` on `val40`); `spurious/win` dropped `51.1%` (`1.326 -> 0.649`), `matched_F = 0.9100`, `50/50` exact optimal (median `0.544s`). |
| **P5b** | **`exp005` full 31k crops (Focal-Tversky + clDice + 8D emb + EMA) + P4f/P5b graph** | — | `0.7819` | `0.7917` | — | — | **`0.7741`** | **`0.7882`** | **Official Kaggle submission (`p5b_sub_v1.csv.zip`)**. Private LB beat Public LB by `+0.0141` and closely tracked zero-leakage `val40`. |
| **P6b** | `exp005` + `exp006` ConvNeXt-Base 384 dual-backbone fusion | `0.8297` | `0.8000` | `0.8059` | `0.7076` | — | — | — | First break above `0.80` on both `val40` and `all50`. |
| **P6c-v2** | **Dual-backbone fusion + refined 70-dim graph backend (Local Best)** | — | — | **`0.8114`** | **`0.7156`** | `0.5482` *(OOF26)* | *est. ~0.795* | — | Best overall end-to-end model (`non-dense OOF26 = 0.8203`, `0` collapsed wells). |
| **P12–P17b / B1** | 4090 `exp009_antitouch` + 2×T4 `Swin-v2` + 4090 `Super Pairwise V2/V2.5` (27ch patch ResNet34) | — | — | *stalled* | `~0.7158` | `0.5735` *(T2)* | — | — | **Critical scientific inflection point**: massive submodule gains failed to move end-to-end `OOF26` due to irreversible 2D skeleton/compressor node corruption. |
| **R1 Phase 0** | **Skeleton-Free Sliding-Window Instance-Native Oracle (`768` win / `384` stride, `1/4` mask, `Q=64`)** | — | — | — | **`0.9710`** | **`0.9924`** | — | — | Broke the `16+` dense-well ceiling from `0.5482` to `0.9924`; `Mask2Former-Lite` 22-curve crossing overfit check passed at `Dice = 0.9979`. |

---

## 2. Key Diagnostic Milestones & Failure Analysis

### A. Early Geometry & Failure Mode Audit (P0 / P0.5)
Auditing ground-truth curves on the official evaluation zone revealed four structural properties of wellbore logs that shaped our entire design:
1. **Strict Depth Monotonicity**: `0 / 2,692,954` depth reversals ($y$ is strictly non-decreasing along every trace).
2. **High Lateral Excursion**: `45.0%` of curve arc length has $|dx/dy| > 2$ and `34.9%` has $|dx/dy| > 4$; `17.9%` of rows contain multi-valued horizontal excursions.
3. **Genuine `null` Gaps**: `5,212` true `null` gaps (`p50/p90/p95 = 55 / 242 / 705 px`)—models must never blindly bridge long gaps with straight lines.
4. **Fragmentation Dominates Error**: On `exp002+v1`, `94.8%` of spurious outputs lay within `<= 4 px` of ground truth but failed `F >= 0.5` due to over-segmentation, while `59.5%` of missed curves were already covered by foreground predictions.

### B. The 3-Level Track-Graph & Exact MILP Breakthrough (P4a → P4f → P6c-v2)
Moving from heuristic linking to global discrete optimization solved the fragmentation/spurious trade-off:
- **2-Port Continuity Constraint**: Each atomic track segment has an upper and lower port; HiGHS MILP enforces that each port connects to at most one continuation edge, preventing greedy multi-branch welding at crossings.
- **Scale & Speed Discipline**: Solving directly on 6k+ raw atomic segments suffers from Top-K edge truncation (`P4g` proved 1-to-1 condensation left `5,072` tracks and `18.5M` candidate edges, dropping Graph Oracle from `0.6463` to `0.5819`). Condensing safe chains into `~1.5k` macro tracks before exact MILP achieved `50/50` provably optimal solutions in `0.544s` median runtime.
- **Validation Discipline**: Early tuning on `dev10` caused `+0.07` optimism (`0.7711` vs `val40 0.7016`). Switching to a strictly frozen well-level **`OOF26`** benchmark (zero overlap with `train153`, `val40`, and `test1000`) eliminated overfitting and produced a Private LB (`0.7882`) that outperformed Public LB (`0.7741`).

### C. Proving the 2D Skeleton Representation Ceiling (P13 → P17b → B1)
Between `P6c-v2` (`0.8114`) and the competition deadline, every isolated component improved dramatically yet end-to-end `OOF26` stayed frozen around `0.7156`:
- `exp009_antitouch` (4090, narrow centerline + explicit junction head): `junc_dice = 0.7923`, 8D embedding SNR jumped **3.8× to `8.98`**.
- `Swin v2` (Kaggle 2×T4): improved validation loss from `1.0057` to `0.9695`.
- `Super Pairwise V2 / V2.5` (4090, 27-channel 3-view `64×64` raw-image patch ResNet34): lifted strict pairwise edge AP from `0.3446` to **`0.4875 – 0.6610`** (`AUC = 0.7834`).

**Stage-by-stage Oracle X-ray exposed the exact physical cause**:
1. **Pre-solver node contamination**: In `16+` dense crossing wells, raw atomic segments extracted from a single-channel 2D foreground skeleton already had **`46.52%` mixed-identity rate**; after graph compression, mixed-identity rate hit **`84.32%`**.
2. **Single-step compressor bleed**: Even with ideal GT grouping, passing `16+` dense wells through the compressor (`T1 -> T2`) lost **`-0.186` to `-0.217` Curve-PQ** (`0.820 -> 0.634` / `0.790 -> 0.574`).
3. **Why better edge scorers cannot fix dirty nodes**: A pairwise graph solver can only decide *which nodes to link*—it cannot un-weld two curves that were already merged into the same node during 2D skeletonization.

---

## 3. Paradigm Shift: Skeleton-Free Instance-Native Architecture (R1)

To eliminate 2D skeletonization and node compression altogether, we designed and validated **R1**:
- **Representation**: Cut each wellbore log into `768`-px tall sliding windows (`stride = 384`, 50% vertical overlap). Predict `Q = 64` independent instance masks directly at `1/4` resolution via a Query-based segmentation decoder (`Mask2Former-Lite`), so crossing curves occupy separate mask channels rather than colliding in one binary foreground map.
- **Cross-Window Stitching**: Match predicted instances across overlapping `384`-px bands via Hungarian assignment on mask overlap, then extract ordered polylines per instance.
- **Phase 0 Oracle Verification** (strictly on the same frozen `OOF26` split):
  - **All 26 wells**: **`0.970985`** (vs `P6c-v2` `0.715624`)
  - **`16+` dense wells**: **`0.992420`** (vs `P6c-v2` `0.548150`)
  - **Non-dense wells**: **`0.957588`** (vs `P6c-v2` `0.820296`)
  - Max active curves per window: `24` (`train153`) / `22` (`OOF26`), well within `Q = 64`; peak RSS `1.42 GB`.
- **Phase 1 Sanity Check**: `Mask2Former-Lite` (local ImageNet ResNet34 + 50% real `train153` windows / 50% online synthetic dense crossing windows) passed single-window 22-curve crossing overfit at **`Dice = 0.997947`** (`7.3s`, `0.72 GB` CUDA memory).

---

## 4. Engineering Methodology & Lessons Learned

1. **Always Run an End-to-End Representation Oracle on Day 1**: Measure the GT ceiling of every intermediate representation—specifically on the hardest tail subset (`16+` dense crossings)—before investing heavy GPU hours into downstream tuning.
2. **Circuit-Break When Proxy Metrics Diverge from End-to-End OOF**: Two consecutive iterations where submodule metrics surge (`+41%` AP, `3.8×` SNR) while end-to-end OOF stays flat (`< +0.005`) is a definitive signal of an upstream representation bottleneck, not an under-tuned module.
3. **Validate Cheaply Before Scaling Paid Compute**: Zero-cost local Oracle and small-scale sanity checks yield far higher ROI than scaling unverified patches on rented high-end GPUs.
4. **Decouple Compute Roles Across Heterogeneous Hardware**: Separate GPU feature/model training, local sparse feature extraction/caching, and high-core-count CPU (`96`-core Slurm) exact MILP solving/sweeping with strict memory guards (`50ms` process-tree RSS caps).
