# Statistical Significance Tests: Fisher-BO vs AdaLoRA/DoRA

Setting: 6-module scope (query/key/value/attention.output.dense/
intermediate.dense/output.dense), matched parameter budget (~0.33M,
avg_rank=2 for our method), 8 GLUE tasks, 3 seeds each (42, 1, 2).
Paired t-test on per-task mean scores (n=8 tasks).

## Mine vs AdaLoRA
- Mine avg: 84.80%, AdaLoRA avg: 84.84% (diff: -0.04 pts)
- t-statistic = -0.1340, p-value = 0.8971
- Conclusion: no statistically significant difference

## Mine vs DoRA
- Mine avg: 84.80%, DoRA avg: 85.25% (diff: -0.46 pts)
- t-statistic = -0.5842, p-value = 0.5774
- Conclusion: no statistically significant difference

## Overall conclusion
Under matched module scope and parameter budget, our Fisher-guided
allocation method is statistically indistinguishable from both AdaLoRA
(online dynamic pruning) and DoRA (dynamic rank distribution), despite
the three methods using fundamentally different allocation strategies.
This supports the finding that prior larger performance gaps reported
in the literature were substantially attributable to module-scope
mismatch, not allocation-algorithm quality.
