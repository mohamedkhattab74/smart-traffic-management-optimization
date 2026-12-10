# Final Report Outline

Use this outline to turn the verified `results-full/` artifacts into the course report. Do not fill the results or discussion sections from `results/`, which is the quick smoke subset. If `results-full/run_manifest.json` does not identify a full run and expected outputs are absent, state that final evaluation is pending.

1. **Introduction** — problem, objectives, scope, and contributions.
2. **Background** — signal phases, cycle/lost time, GA, GP, forecasting, and stacking.
3. **Environment and justification** — custom simulator, intersection, vehicles/signals, demand generator, assumptions, and alternatives considered.
4. **Experimental protocol** — scenario splits, seeds, independent test, common random numbers, metrics, cost weights, software/hardware, and reproducibility.
5. **Baseline** — fixed-time controller and persistence forecast.
6. **Genetic algorithm** — chromosome and decoding/repair, fitness, operators, settings, validation selection, and convergence.
7. **Genetic programming** — terminals/functions, limits, penalties, operators, validation-selected rule, readable rule interpretation, and bloat control.
8. **Prediction and ensemble** — target/features, temporal and scenario leakage controls, candidate models, grouped OOF stacking, metrics, and GP integration.
9. **Results** — report controller results overall and by level/pattern, seen vs. unseen demand, paired tests and effect sizes, predictor quality, GP vs. GP+Ensemble ablation, and compute cost. Link every number to a generated table/figure.
10. **Discussion** — trade-offs, high-demand switching losses, forecast-to-control gap, noise floor, failures, practical meaning, limits, and threats to validity.
11. **Conclusion and future work** — answer each objective and identify SUMO, real data, multi-intersection coordination, multi-objective search, and online adaptation as future work.
12. **References** — use the candidate bibliography in README; verify every entry against its original source.
13. **Appendices** — full configuration table, command/environment manifest, traceability matrix, and additional plots/tables.

## Results artifact map

| Report content | Artifact |
|---|---|
| Raw per-scenario controller outcomes | `results-full/test_episode_metrics.csv` |
| Overall and level/pattern summaries | `results-full/summary_by_controller_level_pattern.csv` |
| Run-level variability | `results-full/summary_by_run.csv` |
| Paired controller tests | `results-full/stat_tests.csv` |
| Prediction scores and stacking | `results-full/prediction_metrics.csv` and `results-full/figures/prediction_*.png` |
| Training/evaluation computational cost | `results-full/computational_cost.csv` |
| Reproducibility, stage and dependency versions | `results-full/run_manifest.json` |
| Representative controller behavior | `results-full/trace_*.csv` and trace/queue figures |
| Consolidated tables | `results-full/report_tables.md` |

Always state units, aggregation level, number of scenarios/runs, and whether lower or higher is better. Do not describe statistical significance without the paired sample size and measured difference.
