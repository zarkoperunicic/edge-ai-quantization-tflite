# Dataset A

Metrics are arithmetic means across benchmark runs. Accuracy changes are relative to FP32 and expressed in percentage points (pp). An accuracy loss of at most 2 pp is acceptable. A loss of at most 1 pp is preferred.

The Pareto front maximizes accuracy and minimizes p95 latency. The charts omit dynamic INT8 because its high latency would compress the horizontal scale. The tables and Pareto analysis include all variants.

**Pareto-optimal variants** — FP16 PTQ, INT8 full PTQ

| Model variant | Accuracy (%) | Accuracy change vs. FP32 (pp) | p95 latency (ms) | Peak RAM (MB) | Model size (MB) | Meets accuracy criterion | Pareto optimal | Interpretation |
|---|---:|---:|---:|---:|---:|---|---|---|
| FP32 TFLite | 98.96 | 0.00 | 4.45 | 360.1 | 8.47 | Yes (preferred) | No | Reference model for accuracy and latency. |
| FP16 PTQ | 98.96 | 0.00 | 4.34 | 383.3 | 4.26 | Yes (preferred) | Yes | Matches FP32 accuracy but reduces model size less than full INT8 PTQ. |
| INT8 dynamic | 98.84 | -0.12 | 93.34 | 375.7 | 2.39 | Yes (preferred) | No | Dominated by FP32, with much higher p95 latency. |
| INT8 full PTQ | 98.72 | -0.24 | 3.56 | 363.7 | 2.59 | Yes (preferred) | Yes | Lowest p95 latency, with a small accuracy loss and a smaller model than FP32. |
