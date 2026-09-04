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
adalora_scores = load_scores(
    '/home/m143140016/reference_repos/DoRA/results_env_test_adalora_6module/{task}_seed{seed}/final_results.json',
    tasks, seeds
)

print("Paired t-test: Mine vs AdaLoRA (per-task mean scores)")
mine_means = [np.mean(mine_scores[t]) for t in tasks if t in mine_scores and t in adalora_scores]
ada_means = [np.mean(adalora_scores[t]) for t in tasks if t in mine_scores and t in adalora_scores]
t_stat, p_value = stats.ttest_rel(mine_means, ada_means)
print(f"t-statistic={t_stat:.4f}, p-value={p_value:.4f}")
print(f"Mine avg={np.mean(mine_means)*100:.2f}%, AdaLoRA avg={np.mean(ada_means)*100:.2f}%")
