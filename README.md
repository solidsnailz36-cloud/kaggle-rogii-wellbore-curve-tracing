# ROGII Wellbore Curve Tracing

Recovering individual curves from raster well logs requires following a trace through crossings, dashed strokes and grid lines. This project compares graph-based tracing with direct instance segmentation using Curve-PQ.

## Results

| Experiment | Evaluation | Curve-PQ |
|---|---|---:|
| P5b | Private leaderboard | 0.7882 |
| P5b | Public leaderboard | 0.7741 |
| P6c-v2 | Local, 50 wells | 0.8114 |
| P6c-v2 | Local, 26 held-out wells | 0.7156 |
| R1 | Same 26 wells, capped at 300 tracks per well | 0.3430 |
| R1 geometry oracle | 10 dense wells with at least 16 curves | 0.9924 |

## What the experiments show

The graph pipeline combines pixel predictions with learned edge scores and track filtering. The R1 prototype predicts up to 64 separate masks per window. It links instances by Hungarian matching in the 384-row overlap of adjacent 768-row windows.

The oracle uses ground-truth masks to measure geometric loss. The trained model still fragmented long traces. Eleven wells exceeded 300 tracks. Keeping the 300 largest masks per well restored valid evaluation, but the graph pipeline scored higher on every held-out well.

## Reading the code

- **src/** contains selected preprocessing, training, graph construction and evaluation scripts.
- **r1_inst_native/** contains the query decoder, matching loss, synthetic data generator, oracle and evaluation code.
- **reports/** contains aggregate geometry, overfitting and end-to-end metrics.
- **docs/** covers the competition, experimental results, architecture and project retrospective.

These research scripts require separately obtained competition inputs, the official scoring module, local split metadata and model weights. Adapt the workspace paths before running. The aggregate reports can be read directly.

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [项目复盘](docs/POSTMORTEM.md) | 中文完整复盘、核心结果与求职展示要点 |
| [实验演进](docs/EXPERIMENT_LOG.md) | P0 至 R1 的量化对比、失败案例与误差分析 |
| [架构设计](docs/ARCHITECTURE_NOTES.md) | 两条技术路线、验证协议与工程规范 |
| [赛题说明](docs/COMPETITION.md) | 任务定义与评分规则 |

[R1 evaluation](reports/recheck.json)
