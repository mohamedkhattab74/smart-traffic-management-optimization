# Generated test report

Mode: quick; scenarios: 12.

## Champion results

| controller    | n  | avg_wait | avg_queue | throughput | cost  |
| ------------- | -- | -------- | --------- | ---------- | ----- |
| Baseline      | 12 | 57.074   | 28.259    | 747.500    | 1.333 |
| GA            | 12 | 82.833   | 42.844    | 709.917    | 1.985 |
| GP            | 12 | 45.254   | 22.828    | 759.000    | 1.016 |
| GP + Ensemble | 12 | 35.375   | 17.820    | 763.583    | 0.844 |

## Paired tests

| controller    | metric   | n_pairs | baseline_mean | method_mean | mean_improvement | improved_fraction | wilcoxon_stat | wilcoxon_p |
| ------------- | -------- | ------- | ------------- | ----------- | ---------------- | ----------------- | ------------- | ---------- |
| GA            | avg_wait | 12      | 57.07         | 82.83       | -25.76           | 0.4167            | 16            | 0.07715    |
| GA            | cost     | 12      | 1.333         | 1.985       | -0.6524          | 0.3333            | 17            | 0.09229    |
| GP            | avg_wait | 12      | 57.07         | 45.25       | 11.82            | 0.8333            | 12            | 0.03418    |
| GP            | cost     | 12      | 1.333         | 1.016       | 0.3169           | 0.8333            | 10            | 0.021      |
| GP + Ensemble | avg_wait | 12      | 57.07         | 35.38       | 21.7             | 1                 | 0             | 0.0004883  |
| GP + Ensemble | cost     | 12      | 1.333         | 0.8436      | 0.4891           | 1                 | 0             | 0.0004883  |

All controller methods used the same seeded test scenarios. Each evolved method's three run-best candidates are reported; paired inference uses the validation-selected champion.