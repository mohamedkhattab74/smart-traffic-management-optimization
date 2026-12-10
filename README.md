# Smart Traffic Management and Traffic Light Optimization

A reproducible machine-learning project that compares fixed-time control, a Genetic Algorithm (GA), Genetic Programming (GP), and a GP controller supported by an arrival-prediction ensemble at a simulated four-way intersection.

## Problem and objectives

Congestion and long waits can arise when a fixed signal plan does not respond to changing arrivals. This project asks whether evolutionary timing plans, an adaptive GP rule, and short-horizon traffic forecasts can improve control under the same seeded demand scenarios. The work also compares forecast accuracy separately from control performance.

## Architecture and workflow

```mermaid
flowchart LR
    C[Central configuration] --> S[Seeded traffic scenarios]
    S --> B[Fixed-time baseline]
    S --> GA[GA timing-plan search]
    S --> GP[GP adaptive controller]
    S --> P[Arrival prediction models]
    P --> E[Stacking ensemble]
    E --> GE[GP plus Ensemble controller]
    B --> T[Shared independent test evaluation]
    GA --> T
    GP --> T
    GE --> T
    P --> T
    T --> R[Tables, tests, traces, figures, manifest]
    R --> D[Streamlit dashboard and teaching notebook]
```

The simulation and models are implemented in `traffic/`. `run_experiments.py` runs baseline, GA, GP, prediction, GP + Ensemble, and evaluation stages. The dashboard and notebook load saved artifacts; they do not retrain controllers during ordinary use.

## Simulation environment

The custom deterministic simulator models one four-way, eight-lane intersection with four protected phases. Episodes last 1,800 seconds at one-second steps. Vehicles have approach and crossing delays; signal changes include 3 seconds yellow, 1 second all-red, and 2 seconds startup loss. The baseline plan uses greens `[30, 15, 30, 15]` seconds.

Demand levels are low, medium, and high; the scenario generator includes constant, shifted, and surge arrival patterns. The independent test set also includes `heavy_left` demand (35% left-turn share, versus the ordinary 20%). Its 60 scenarios contain 20 per demand level and five scenarios per level/pattern combination.

The simulator is intentionally smaller and more controllable than a microscopic traffic package. It does not model car-following, lane changes, pedestrians, conflicting turns, sensor errors, or network spillback. Results demonstrate methods in this synthetic setting; they do not establish field performance.

## Controllers and prediction

- **Baseline:** fixed-time green plan, used as the common control reference.
- **GA:** a ten-value real-valued chromosome encodes two five-value timing plans, one for each half of an episode. Tournament selection, BLX-α crossover, Gaussian mutation, elitism, and bounded plan repair search the timing space.
- **GP:** a size-limited expression tree scores phases from traffic observations. Protected operators, parsimony, rejected-action penalties, and simulator-enforced phase constraints bound behavior. `MAX_RED` causes GP to request an overdue phase; at `MAX_GREEN`, the simulator's cyclic phase override takes precedence.
- **Prediction ensemble:** Random Forest, HistGradientBoosting, and Ridge predict phase-lane arrivals over the next 60 seconds. Features use only arrivals before the feature time. Scenario-grouped out-of-fold predictions train a non-negative stacking model. Validation MAE chooses the individual comparator; a privileged Oracle is included as a reference only.
- **GP + Ensemble:** the GP rule receives the forecast through the prediction terminal. The test comparison measures whether forecast accuracy translates into better control.

## Experimental setup and reproducibility

The configured sets contain 18 training scenarios, 9 validation scenarios, 63 prediction-training scenarios, and 60 independent test scenarios. GA seeds are 11, 22, and 33; GP and GP + Ensemble seeds are 101, 202, and 303. Validation data selects each method's champion. The independent test uses the same seeded scenarios for every method and is not used to tune controllers.

The composite episode cost combines normalized average wait, average queue, maximum queue, maximum vehicle wait, and unserved fraction with weights 0.40, 0.20, 0.10, 0.10, and 0.20. Additional reported measures include the 95th-percentile wait, throughput, travel time, prediction MAE/RMSE/R², simulation and fitness evaluation counts, and runtime. Controller comparisons use paired Wilcoxon tests; Holm correction is applied separately for each metric across the four controller comparisons.

`results-full/run_manifest.json` records Python and package versions, configuration, stage modes, and run duration. The completed full workflow took about 64.5 minutes on the recorded machine. Do not rerun it just to view the results: the full metrics and required model artifact are included in `results-full/`.

## Full evaluation results

Means below are for the validation-selected champion on the 60 shared test scenarios. Throughput is the number of vehicles discharged during each 1,800-second episode, not an hourly rate.

| Controller | Average wait (s) | Average queue (vehicles) | Throughput (vehicles/episode) | Composite cost |
|---|---:|---:|---:|---:|
| Baseline | 57.623 | 29.372 | 767.567 | 1.371 |
| GA | 55.203 | 27.847 | 770.667 | 1.345 |
| GP | 27.390 | 13.512 | 793.900 | 0.663 |
| GP + Ensemble | 27.317 | 13.462 | 793.767 | 0.661 |

GP substantially improved average wait and composite cost over the baseline; both differences remain significant after Holm correction (adjusted p = 6.52×10⁻¹¹). GA reduced mean wait by 2.420 seconds (adjusted p = 0.0433), while its cost reduction was not significant after correction (adjusted p = 0.0668).

GP + Ensemble's numerical edge over GP is very small: 0.0736 seconds in mean wait and 0.00241 in cost. The direct paired ablation found no statistically significant difference (p = 0.632 for wait; p = 0.571 for cost). **The results do not show that the ensemble improved traffic control over GP.** Stacking slightly reduced predictor test MAE versus HGB (2.1786 vs. 2.1811), but that did not yield a measurable control improvement. The Oracle MAE of 1.9886 is a privileged reference, not a deployable model.

The full training accounting distinguishes calls, cache misses, and simulation episodes:

| Method | Fitness evaluation calls | Unique fitness evaluations | Training simulation episodes | Evolution/validation runtime (s) |
|---|---:|---:|---:|---:|
| GA | 4,680 | 4,407 | 79,326 | 1,465.5 |
| GP | 3,750 | 1,186 | 21,348 | 928.4 |
| GP + Ensemble | 3,750 | 1,472 | 26,496 | 1,342.5 |

Runtime is hardware-specific. The detailed predictor fit/inference and per-run test accounting is in `results-full/computational_cost.csv`.

For scenario-level rows, by-level/pattern summaries, run variability, paired tests, computational cost, traces, and figures, see `results-full/`. In particular, `report_tables.md` and `stat_tests.csv` contain the reported comparisons.

## Repository map

```text
app.py                         Streamlit dashboard
run_experiments.py             Experiment workflow CLI
traffic/                       Simulator, scenarios, controllers, GA, GP, prediction, evaluation, SVG visualization
tests/                         Unit, regression, and dashboard tests
notebooks/                     Teaching notebook (executed and source copies)
results/                       Quick smoke-run artifacts
results-full/                  Final full metrics, models, manifest, reports, traces, and figures
docs/                          Audit, setup verification, design decisions, demo guide, report outline
Smart_Traffic_Management_Blueprint.md  Project specification and technical rationale
```

The original course handout is not part of this repository. `Project ML.docx` is excluded by `.gitignore`; consult the course materials separately.

## Windows installation

Use Python 3.11 or newer from PowerShell in the project directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For notebook support, install the optional Jupyter dependencies and register the project environment as a kernel:

```powershell
python -m pip install -r requirements-notebook.txt
python -m ipykernel install --user --name smart-traffic --display-name "Python (Smart Traffic)"
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` for the commands.

## Run experiments

The quick workflow checks the full pipeline with reduced scenario/population sizes:

```powershell
.venv\Scripts\python.exe run_experiments.py --stage all --quick --results-dir results
```

The full command reproduces the final evaluation in a separate folder. It is compute-intensive and overwrites files in the selected output folder, so use a new folder to preserve the included results:

```powershell
.venv\Scripts\python.exe run_experiments.py --stage all --workers 4 --results-dir results-reproduction
```

The stages can also run separately in this order: `baseline`, `ga`, `gp`, `predict`, `gp_ens`, and `evaluate`. Prediction must run before GP + Ensemble; trained artifacts must exist before evaluation.

## Dashboard

Launch the Streamlit app from the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

It provides Live simulation, Controller comparison, Prediction models, GA evolution, GP rule, and Experiment setup tabs. The included full results load by default. A selected quick-results folder is explicitly labeled as non-final. Set `TRAFFIC_RESULTS_DIR` to use another result folder.

## Teaching notebook

The executed notebook includes saved outputs and has been run successfully in a Jupyter kernel. Open it from the project root:

```powershell
.venv\Scripts\python.exe -m jupyter lab notebooks\Smart_Traffic_Management_Explainer.ipynb
```

The notebook uses the included models and results and runs one deterministic demonstration episode; it does not retrain the full experiment. `Smart_Traffic_Management_Explainer_Source.ipynb` is the output-free editable copy.

## Tests

Run the existing test suite:

```powershell
.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-tmp
```

Latest verification: 37 tests passed. See `docs/CLEAN_SETUP_VERIFICATION.md` for clean-environment details and `docs/PROJECT_COMPLETION_AUDIT.md` for the acceptance checklist.

## Limitations and future work

The simulator is synthetic, models only one intersection, and omits several real-world traffic effects. The configured saturation rates and objective weights are modelling choices. Next steps include SUMO validation, traffic-data calibration, multi-intersection coordination, pedestrian and safety constraints, and sensitivity analysis for objective weights and demand shifts.

## References

Candidate references from the project specification are listed below. Verify each bibliographic entry against its original source before submission; record software versions from the full manifest.

1. P. A. Lopez et al., “Microscopic Traffic Simulation using SUMO,” *Proc. IEEE ITSC*, 2018.
2. F. V. Webster, *Traffic Signal Settings*, Road Research Technical Paper No. 39, HMSO, 1958.
3. J. H. Holland, *Adaptation in Natural and Artificial Systems*, University of Michigan Press, 1975.
4. L. J. Eshelman and J. D. Schaffer, “Real-Coded Genetic Algorithms and Interval-Schemata,” *Foundations of Genetic Algorithms 2*, 1993.
5. J. R. Koza, *Genetic Programming: On the Programming of Computers by Means of Natural Selection*, MIT Press, 1992.
6. L. Breiman, “Random Forests,” *Machine Learning*, 45(1), 2001.
7. J. H. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *Annals of Statistics*, 29(5), 2001.
8. D. H. Wolpert, “Stacked Generalization,” *Neural Networks*, 5(2), 1992.
9. F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, 12, 2011.
10. Streamlit documentation, [docs.streamlit.io](https://docs.streamlit.io), accessed 2026-12-06.
11. Transportation Research Board, *Highway Capacity Manual*. Configured saturation rates are modelling assumptions, not claimed HCM values.
12. P. Virtanen et al., “SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python,” *Nature Methods*, 17, 2020.
