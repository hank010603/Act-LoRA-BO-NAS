# EMA Continuous Fisher Tracking vs Discrete Checkpoint Probing

Setting: RTE task, 6-module scope, avg_rank=4 (663,552 params),
--enable_dynamic_reallocation with checkpoints at 30%/60% of training,
3 seeds (42, 1, 2).

## Baseline (independent probe at each checkpoint)
- seed=42: 77.98% | seed=1: 77.26% | seed=2: 78.70%
- 3-seed average: 77.98%

## EMA (continuously-accumulated Fisher scores via forward+backward
   hooks on every real training step, beta=0.9)
- seed=42: 76.90% | seed=1: 78.34% | seed=2: 78.70%
- 3-seed average: 77.98%

## Conclusion
The two 3-seed averages are identical (77.98% = 77.98%). Switching
from discrete independent re-probing to continuous EMA-based tracking
of Fisher importance did not produce any measurable improvement. This
rules out "probe timing/frequency" as the bottleneck explaining the
remaining gap to DoRA -- DoRA's true advantage likely lies in *what*
is measured (actual weight-update contribution ratio, per its
update_importance_score formula) rather than *when* it is measured.
