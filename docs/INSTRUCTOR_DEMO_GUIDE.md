# Instructor Demonstration Guide

Status: **Full evaluation and real Jupyter-kernel execution complete.** The results below are from `results-full/` and the full manifest. Do not substitute the quick smoke-run figures.

## Preflight

From the project root, confirm `results-full/test_episode_metrics.csv` exists and `results-full/run_manifest.json` says `mode: full`. If not, the full evaluation is not complete. Launch the dashboard with:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

To open the teaching notebook, use a Jupyter installation that can see the project `.venv` kernel, start from this folder, then open `notebooks/Smart_Traffic_Management_Explainer.ipynb`. The notebook uses saved artifacts and one deterministic demonstration episode; it does not retrain models.

## Verified full-run results

The completed run used 60 independent test scenarios (20 per demand level; 15 test-only `heavy_left` scenarios), three seeds per evolutionary method, and identical test scenarios for every controller. The champion was selected using validation data. The test file has 600 rows, no duplicate controller/run/scenario keys, and no non-finite numeric values. The full training and evaluation workflow took 3,869.3 seconds (about 64.5 minutes) on the recorded machine.

| Validation-selected controller | Mean wait (s) | Mean queue (vehicles) | Throughput (vehicles/hour) | Cost |
|---|---:|---:|---:|---:|
| Baseline | 57.623 | 29.372 | 767.567 | 1.371 |
| GA | 55.203 | 27.847 | 770.667 | 1.345 |
| GP | 27.390 | 13.512 | 793.900 | 0.663 |
| GP + Ensemble | 27.317 | 13.462 | 793.767 | 0.661 |

Paired Wilcoxon tests compare each validation-selected controller with the baseline and directly compare GP + Ensemble against GP. Holm correction is applied separately across the four controller comparisons for each metric. GA's average-wait difference remains significant after correction (mean improvement 2.420 s, adjusted p=0.0433); its cost difference does not (0.0264, adjusted p=0.0668). GP and GP + Ensemble improve wait and cost over baseline (adjusted p=6.52×10⁻¹¹ for each). The ensemble's advantage over GP is tiny and not statistically significant: 0.0736 s mean wait (p=0.632) and 0.00241 cost (p=0.571). Do not claim the ensemble improves traffic-control performance based on this test. It slightly improves forecast MAE over HGB (2.1786 vs. 2.1811 on test), but that forecast change did not produce a measurable control benefit here.

Interpret these results within the synthetic, single-intersection simulator only. They do not establish field performance. See `results-full/report_tables.md`, `stat_tests.csv`, `prediction_metrics.csv`, and `computational_cost.csv` for exact report tables.

## Suggested 12–15 minute sequence

| Time | Show | Talking points |
|---|---|---|
| 0:00–1:30 | Notebook Part 1 and dashboard Experiment Setup | One synthetic four-way intersection, eight lanes, four protected phases; fixed seeds and reproducible configuration. State the single-intersection synthetic-data limitation up front. |
| 1:30–3:30 | Dashboard Live Simulation | Choose a demand pattern and run a deterministic baseline or evolved controller. Use Play/Pause and the time slider to inspect queues, green phase, yellow/all-red transition, and the per-episode metrics. Use “Compare all controllers” to keep the exact scenario fixed. |
| 3:30–5:00 | Notebook Parts 2–3 | Explain spawn-to-queue approach delay, FIFO discharge, clearance, baseline cycle, and why a simple baseline is necessary. |
| 5:00–7:00 | Dashboard GA Evolution and notebook Part 4 | Show the actual saved 10-gene chromosome, decoded early/late green plans, and the champion run's convergence. Explain that validation cost selects the champion. |
| 7:00–9:00 | Dashboard GP Rule and notebook Part 5 | Read the saved rule, show its tree and decision samples, then compare its phase scores under different observations. Explain protected operators and tree size limits. |
| 9:00–10:30 | Notebook MAX_RED / MAX_GREEN explanation | The GP overdue-phase request is made at the MAX_RED threshold. If it coincides with MAX_GREEN, the environment's next-cyclic hard override wins; MAX_RED is not an independent hard deadline. |
| 10:30–12:00 | Dashboard Prediction Models and notebook Part 6 | State the 60-second phase-arrival target, past-only features, grouped scenario OOF stacking, validation-selected comparator, and privileged Oracle reference. Keep prediction accuracy separate from traffic-control performance. |
| 12:00–14:30 | Dashboard Controller Comparison and notebook Part 8 | Use the full-run controller and prediction metrics, paired tests, per-load/pattern results, and measured cost. State plainly that the ensemble's small control difference from GP was not significant. |
| 14:30–15:00 | Notebook Part 9 | Close with model limitations and what real deployment would require. |

## Figures to discuss

Use the figures in `results-full/figures/` only after confirming the full manifest:

- `test_avg_wait.png`, `test_avg_queue.png`, `test_throughput.png`, `test_cost.png`: common test outcomes by controller.
- `load_avg_wait.png`, `load_cost.png`, `in_vs_unseen.png`: demand-level and heavy-left behavior.
- `prediction_mae.png`, `prediction_error_by_load.png`, `prediction_scatter.png`, `prediction_timeseries.png`, `stacking_weights.png`: predictor quality and its variation.
- `ga_convergence.png`, `gp_convergence.png`, `gp_tree.png`: search process and evolved rule.
- `queue_timeseries.png`, `phase_timeline.png`, `vehicle_wait_histogram.png`: one representative recorded evaluation trace.
- `paired_cost_differences.png`, `computational_cost.png`: paired improvements and measured test runtime.

The quick result folder `results/figures/` remains a smoke-test snapshot; explicitly call it “quick” if shown.

## Short algorithm explanations

- **GA:** a fixed-size chromosome encodes two four-phase green plans plus their cycle lengths. It uses tournament selection, BLX-α crossover, Gaussian mutation, and elitism to minimize normalized episode cost.
- **GP:** a size-limited expression tree scores phases from queue, wait, approaching traffic, and time-since-green terminals. The rule is adaptive, but all requests remain subject to the simulator's minimum-green, clearance, and maximum-green rules.
- **Ensemble:** Random Forest, HistGradientBoosting, and Ridge predict next-60-second phase arrivals. A non-negative linear stacking model combines grouped out-of-fold base predictions. GP + Ensemble exposes that forecast through terminal `PA`.

## Instructor questions and answer guidance

1. **Why this problem?** It makes the three course methods concrete and supports interpretable traffic metrics.
2. **Why simulation?** Seeded demand gives repeatable, common-random-number tests; it trades real-world validity for control and reproducibility.
3. **Why one intersection?** It bounds the project scope and makes phase competition and each controller explainable.
4. **What is simplified?** No car-following, lane changes, pedestrians, turning conflicts, sensor noise, or network spillback.
5. **Why a baseline?** It gives a reference that demonstrates whether added search/control helps.
6. **Why GA?** The timing-plan problem is naturally a bounded numeric search.
7. **Why GP?** It searches rule structure rather than only numeric settings.
8. **How do GA and GP differ?** GA changes a fixed ten-value encoding; GP changes an expression tree.
9. **What do GA genes encode?** Two five-gene plans: cycle length and four relative phase weights for each time block.
10. **What is the GA objective?** Mean normalized episode cost over training scenarios, then validation cost for champion selection.
11. **Why tournament selection?** It is simple selection pressure for a cost-minimization search.
12. **Why BLX-α?** It mixes numeric parents and allows bounded-range exploration around their interval.
13. **Why Gaussian mutation?** It makes local continuous gene changes; decoding repairs feasible greens.
14. **What does a GP rule output?** A score for each phase; the highest legal score requests the next green.
15. **Why protected operators and tree limits?** To keep evaluation finite and candidate rules bounded and explainable.
16. **How is starvation handled?** GP requests the most overdue phase at MAX_RED; MAX_GREEN forces cyclic progress. At a coincident boundary, the environment wins.
17. **Is MAX_RED a hard deadline?** No. It is a GP request threshold. The environment can override it at MAX_GREEN; explain the tested precedence precisely.
18. **What does the predictor forecast?** Counts in each phase's lanes over the next 60 seconds.
19. **What are its features?** Rolling historical counts, a trend, time, and phase indicators, all using arrivals strictly before the feature time.
20. **Why three models?** Forest, boosting, and regularized linear regression provide different model families.
21. **Why stacking?** A learned non-negative regression combination; grouped OOF predictions avoid same-scenario leakage into the meta-learner.
22. **What is leakage?** Using future or held-out information to build features, fit, select, or tune a model.
23. **Why validation and test separately?** Validation selects candidates/comparators; independent test estimates final performance once.
24. **What is heavy-left?** A test-only scenario pattern with 35% left-turn share, versus the configured 20% ordinary share.
25. **How is controller fairness supported?** The same seeded test scenario arrivals are run for each method and paired by scenario ID.
26. **What if GA is worse?** In this run GA is slightly better than baseline on wait and cost; after Holm adjustment only its wait difference is significant. Inspect per-demand results and trade-offs, and never tune against the test set.
27. **MAE vs RMSE?** MAE averages absolute errors; RMSE weights large errors more through squaring.
28. **What is the Oracle?** A privileged conditional-rate reference from the simulator generator, not a deployable learned predictor.
29. **Why might better forecasts fail to improve control?** The rule, phase constraints, and control objective mediate whether forecasts change useful actions.
30. **What does a p-value establish?** Under the paired-test assumptions it measures evidence against a zero-difference null; it does not establish practical importance or causality.
31. **What is compute cost?** Distinguish fitness calls, unique cached evaluations, simulated episodes, model fitting/inference, and test wall time.
32. **What is the contribution?** A reproducible comparison of hand-written GA, GP, and integrated ensemble-supported control in one defined simulator.
33. **What would improve it?** Detector-data calibration, more intersections, broader unseen conditions, pedestrian/safety modeling, and SUMO or field validation.
34. **How to answer unexpected results?** Verify counts, scenario pairing, split isolation, and metric definitions first; then treat possible causes as hypotheses.
35. **Can it control a real city now?** No. It lacks calibration, operational safety validation, real detector integration, and deployment approvals.

For expanded answers and interactive code, use Parts 1–10 of the notebook. Students should verify every claim and explain it in their own words.

## Difficult questions and honest answers

- **“Did the ensemble improve traffic control?”** It reduced champion mean wait by just 0.074 seconds and cost by 0.0024 versus GP; paired p-values are 0.632 and 0.571. This test provides no evidence of a control improvement. Predictor MAE alone cannot establish one.
- **“Why is GA close to baseline?”** In this run GA reduces mean wait by 2.420 seconds and cost by 0.0264. The wait difference survives Holm correction; the cost difference does not. Possible causes such as representation and search budget should be presented as hypotheses, not established explanations.
- **“Does the GP guarantee a maximum red of 120 seconds?”** No independent hard deadline. MAX_RED triggers a GP request; simulator MAX_GREEN can override it. Show the unit tests and exact rule.
- **“Why no real dataset?”** It is a deliberate simulation choice from the Blueprint. Synthetic results demonstrate methods, not external validity.
- **“Can the Oracle be deployed?”** No. It uses known conditional scenario-generation rates and is included only as a privileged reference.
- **“Is the study reproducible?”** Point to fixed seeds, settings in the manifest, package versions, and exact CLI command; note platform/version differences can change runtime and floating-point details.
- **“What if full results are absent?”** Say the full study is incomplete. Do not substitute quick metrics as final evidence.

## Remaining limitations / follow-up

- The full-results notebook was executed in the project Python 3 Jupyter kernel: all 13 code cells completed with zero errors, emitting five PNG plots and one SVG. Review the notebook outputs in Jupyter before presenting.
- The clean environment uses Python 3.13.16; notebook execution tooling is not part of the pinned app requirements.
- The official course policy on AI assistance remains the student's responsibility to confirm.
