# Generated test report

Mode: full; scenarios: 60.

## Champion results

| controller    | n  | avg_wait | avg_queue | throughput | cost  |
| ------------- | -- | -------- | --------- | ---------- | ----- |
| Baseline      | 60 | 57.623   | 29.372    | 767.567    | 1.371 |
| GA            | 60 | 55.203   | 27.847    | 770.667    | 1.345 |
| GP            | 60 | 27.390   | 13.512    | 793.900    | 0.663 |
| GP + Ensemble | 60 | 27.317   | 13.462    | 793.767    | 0.661 |

## Paired tests

| controller    | reference | metric   | n_pairs | reference_mean | method_mean | mean_improvement | improved_fraction | wilcoxon_stat | wilcoxon_p | wilcoxon_p_holm |
| ------------- | --------- | -------- | ------- | -------------- | ----------- | ---------------- | ----------------- | ------------- | ---------- | --------------- |
| GA            | Baseline  | avg_wait | 60      | 57.62          | 55.2        | 2.42             | 0.7833            | 603           | 0.02163    | 0.04326         |
| GA            | Baseline  | cost     | 60      | 1.371          | 1.345       | 0.02643          | 0.7667            | 626           | 0.03338    | 0.06676         |
| GP            | Baseline  | avg_wait | 60      | 57.62          | 27.39       | 30.23            | 1                 | 0             | 1.63e-11   | 6.518e-11       |
| GP            | Baseline  | cost     | 60      | 1.371          | 0.6632      | 0.7078           | 1                 | 0             | 1.63e-11   | 6.518e-11       |
| GP + Ensemble | Baseline  | avg_wait | 60      | 57.62          | 27.32       | 30.31            | 1                 | 0             | 1.63e-11   | 6.518e-11       |
| GP + Ensemble | Baseline  | cost     | 60      | 1.371          | 0.6608      | 0.7102           | 1                 | 0             | 1.63e-11   | 6.518e-11       |
| GP + Ensemble | GP        | avg_wait | 60      | 27.39          | 27.32       | 0.07356          | 0.4833            | 850           | 0.6323     | 0.6323          |
| GP + Ensemble | GP        | cost     | 60      | 0.6632         | 0.6608      | 0.002411         | 0.5167            | 838           | 0.5708     | 0.5708          |

All controller methods used the same seeded test scenarios. Each evolved method's three run-best candidates are reported; paired inference uses the validation-selected champion. GP + Ensemble is also paired directly against GP for the ablation comparison; `reference` identifies the comparison method. Holm-adjusted p-values correct the paired controller comparisons separately for each metric.