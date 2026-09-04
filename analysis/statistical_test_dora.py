import json
import numpy as np
from scipy import stats

def load_scores(pattern, tasks, seeds):
    all_scores = {}
    for task in tasks:
        scores = []
        for seed in seeds:
            path = pattern.format(task=task, seed=seed)
            try:
                d = json.load(open(path))
                scores.append(d['final_score'])
            except FileNotFoundError:
                pass
        if len(scores) == len(seeds):
            all_scores[task] = scores
    return all_scores

tasks = ['sst2', 'qnli', 'mrpc', 'cola', 'rte', 'stsb', 'qqp', 'mnli']
seeds = [42, 1, 2]

mine_scores = load_scores(
    './results/{task}_6module_rank2_seed{seed}/final_results.json',
    tasks, seeds
)

print("Mine per-task means:")
for t in tasks:
    if t in mine_scores:
        print(f"  {t}: {np.mean(mine_scores[t])*100:.2f}%")

# DoRA official results (from earlier verified reproduction, single run per task/seed)
# NOTE: fill in from your DoRA official reproduction results if per-seed
# breakdown is available; otherwise this reports descriptive comparison only.
dora_means = {
    'rte': 0.7690, 'mrpc': 0.8815, 'stsb': 0.9071, 'cola': 0.6298,
    'sst2': 0.9442, 'qnli': 0.9262, 'qqp': 0.8943, 'mnli': 0.8683,
}

mine_vals = [np.mean(mine_scores[t]) for t in tasks if t in mine_scores]
dora_vals = [dora_means[t] for t in tasks if t in mine_scores]

t_stat, p_value = stats.ttest_rel(mine_vals, dora_vals)
print(f"\nPaired t-test: Mine vs DoRA (per-task mean scores)")
print(f"t-statistic={t_stat:.4f}, p-value={p_value:.4f}")
print(f"Mine avg={np.mean(mine_vals)*100:.2f}%, DoRA avg={np.mean(dora_vals)*100:.2f}%")
