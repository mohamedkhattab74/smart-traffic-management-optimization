# Smart Traffic Management Implementation Report

## Status

The simulator, controllers, full evaluation, reporting, dashboard, and teaching materials are implemented. This report records the six implementation batches, final measured outcomes, submission preparation, validation evidence, and remaining student review items.

## Blueprint correction patches already applied

| Patch | Issue found | Correction |
|---|---|---|
| Oracle reference | The blueprint incorrectly required Oracle MAE to be no greater than persistence MAE and called it a universal noise floor. | Recast it as a privileged conditional expected-rate reference: Bayes-optimal under squared error, but not guaranteed to win on MAE; it is excluded from control and may not use realized future arrivals. |
| Compute accounting | Episode estimates omitted runs, validation, GP hall-of-fame selection, caching, and test evaluation. | Separated evaluation calls, cache misses, and simulation episodes; recalculated the uncached upper bound to 220,164 total simulation episodes and described runtime as indicative only. |
| GP starvation | Maximum-green rotation alone did not prevent a GP rule from alternating between a subset of phases. | Added `MAX_RED = 120 s` and a most-overdue-phase service guard, while retaining simulator-enforced maximum green, minimum green, and clearance. |
| Empty and invalid values | Zero-demand reductions/divisions, malformed predictions, non-finite values, invalid controller outputs, constant-target R², and zero-difference Wilcoxon inputs lacked deterministic behavior. | Specified finite outputs, empty-demand metric values, input validation, safe fallback behavior, finite R² rules, and degenerate-statistic behavior. |
| Test-row interpretation | Evaluating all three run-best controllers conflicted with the earlier one-episode-per-controller wording. | Specified one episode per run/controller/scenario, champion-only paired tests, per-run robustness summaries, and one common baseline series. |
| Prediction isolation | The model features were past-only, but the controller boundary did not explicitly forbid future targets or Oracle values. | Specified that GP receives only predictions based on arrivals before the decision time and added a cache-isolation acceptance check. |
| Best-model selection leakage | “Best individual” for the stacking comparison was not tied to a split. | Clarified in the blueprint and code that validation MAE selects the comparator; that choice is frozen before test evaluation. |
| Assignment traceability | The matrix misstated that the test set was used only by `evaluate` and omitted the individual-work requirement. | Corrected the prediction-evaluation exception and mapped individual authorship/AI-policy confirmation to the blueprint. |

## Environment issues encountered

- `python` and the Windows `py` launcher are not on `PATH`.
- The host supplied Python 3.13.16 at a machine-specific location, but it had no pip. It is above the blueprint's Python 3.11 minimum.
- The first `uv` attempt used an inaccessible global cache/managed-Python directory. A workspace-local cache avoided the cache issue.
- Creating a venv with `uv` failed because that bundled interpreter's home directory is read-only. A `.venv-work` environment created with `python -m venv --without-pip` works; `uv pip` is installing into it.
- The first dependency download was blocked by network sandboxing. The approval reviewer allowed the required download; the pinned direct dependencies are installed in the workspace environment.
- The first simulator test expected one controller decision per simulated second, but controllers are correctly not called during clearance. The assertion was corrected to count actual green-state decisions; simulator behavior was not changed.
- The sandbox denies pytest's default shared Temp directory. Checks that need pytest temporary paths run with `--basetemp .pytest-tmp` inside the workspace; one unused `tmp_path` fixture was removed from a test that creates no files.
- The first prediction-stage runs exposed two evaluation bookkeeping errors (`per_scenario_mae` remained after a refactor, then the validation comparator referenced it). Both were corrected before the successful stage run.

## Batch implementation log

### Batch 1: Simulator, scenarios, baseline

- Implemented central configuration, deterministic seeded scenarios, immutable arrival arrays, controller interface, fixed-time control, queue simulator, finite metrics/cost, baseline CLI, and tests.
- Tests: `18 passed in 9.33s` after Batch 2 was added; at Batch 1 completion the suite had `14 passed`.
- CLI: `python run_experiments.py --stage baseline --quick --results-dir .quick-results` completed. Train and validation low-demand means were printed as generated: avg wait 33.867 s / 33.269 s, avg queue 9.458 / 9.695 vehicles, throughput 486.750 / 508.000 vehicles, cost 0.695 / 0.689.
- Mean measured episode time across the seven quick baseline episodes was 0.0420 s in the current environment.

### Batch 2: Genetic Algorithm

- Implemented ten-gene encoding, deterministic green-time repair, tournament selection, BLX-α crossover, Gaussian mutation, elitism, per-run caching, validation champion selection, ordered process-pool evaluation, history and JSON outputs.
- Tests: `18 passed in 9.33s`, including worker-count determinism.
- CLI: `python run_experiments.py --stage ga --quick --results-dir .quick-results` completed: seed 11, train cost 0.6232, validation cost 0.6523, one quick run.
- No deviations recorded.

### Batch 3: Genetic Programming

- Implemented bounded expression trees, seven protected functions, traffic terminals, ramped full/grow initialization, subtree crossover/mutation, size checks, canonical caching, hall-of-fame validation selection, safe compilation, readable simplification, and validation decision explanations.
- Tests: `24 passed in 12.44s`, including worker-count determinism and compiled/interpreted equivalence.
- CLI: `python run_experiments.py --stage gp --quick --results-dir .quick-results` completed: seed 101, train cost 0.4788, validation cost 0.4893; rule `add(Q, add(Q, add(Q, mul(3.7, AW))))`; 9 nodes, depth 5; five decision samples printed from a validation episode.
- Issue resolved: per-decision explanations need the observation at decision time. The simulator trace now stores these snapshots so the explanation comes from the validation episode already counted for champion selection, without adding uncounted simulation episodes.

### Batch 4: Ensemble Prediction and GP + Ensemble

- Implemented past-only 11-feature windows, `[t, t+60)` phase-count targets, RF/HGB/Ridge, scenario-grouped OOF stacking, averaging/persistence/Oracle references, finite metrics, validation-locked model selection, prediction caches, and the GP + Ensemble stage.
- Tests: `31 passed in 12.43s` with workspace-local pytest basetemp.
- CLI `predict --quick`: fitted on 9 pred_train scenarios / 12,564 samples. The validation-selected individual was HGB. On the independent 12-scenario quick test subset, generated Stacking MAE was 2.6541; this is a quick-run result, not a full evaluation conclusion.
- CLI `gp_ens --quick`: seed 101, train cost 0.4350, validation cost 0.4430; prediction caches were built for 4 training and 3 validation scenarios.
- Issue resolved: the first prediction CLI attempt failed during reporting, not model fitting. The reporting errors were fixed and the whole stage rerun successfully.

## Important remaining decision

The assignment requires the student to write and submit their own implementation, experiments, analysis, and report. Its AI-assistance policy is unspecified. Confirm with the instructor before using generated work as submitted work.

### Batch 5: Independent evaluation and reporting

- Implemented `evaluate` plus the ordered `all` workflow. Evaluation loads each run's best GA/GP/GP + Ensemble candidate, runs every candidate and the baseline on identical test scenarios, marks validation champions, and pairs the champion comparisons by scenario.
- Wrote `test_episode_metrics.csv`, `summary_by_controller_level_pattern.csv`, `stat_tests.csv` (Wilcoxon signed-rank for wait and cost), `computational_cost.csv`, representative shift traces, `report_tables.md`, and diagnostic figures. Trace rows include discharged vehicle wait values to support wait-distribution plots.
- Quick test evaluation completed: 12 test scenarios x four method families, including all three evolved run-best candidates for each family. Champion means: baseline cost 1.333, GA 1.985, GP 1.016, GP + Ensemble 0.844; avg waits 57.074 s, 82.833 s, 45.254 s, and 35.375 s respectively. These are quick-subset smoke results only and do not establish full-test performance.
- Added 21 diagnostic figures spanning controller metrics/load response, evolutionary convergence/tree, prediction quality/weights, representative queue/phase/wait traces, paired cost differences, compute time, and seen/unseen load response.
- Issues resolved: an initial paired-statistics builder grouped by a nonexistent `metric` column; it now iterates explicit metrics. Matplotlib's default user cache was not writable, so the project uses a local cache. Pandas' Markdown export required an unpinned `tabulate` dependency, so report tables are rendered directly without adding that dependency.
- Combined-run defect fixed: `all` initially failed because branch-local imports shadowed scenario helpers. The one-command workflow was rerun successfully after removing those imports.

### Batch 6: Dashboard, app checks, and setup documentation

- Implemented six dashboard tabs: Live simulation, Controller comparison, Prediction models, GA evolution, GP rule, and Experiment setup. Added scenario/controller selection, custom seeds outside the test set, all-controller same-scenario comparisons, Play/Pause replay with speed and frame slider, accessible inline SVG intersection frames, model/experiment displays, and exact missing-results instructions.
- Added the dark Streamlit theme in `.streamlit/config.toml`, `traffic/viz.py`, and a reproducible setup/run/check guide in `README.md`.
- Added AppTest and SVG checks. Final check: `33 passed in 22.48s`; `19` Python files compiled successfully.
- Real Streamlit runtime check: the local server health endpoint returned `ok`; the Agent API reported `ready`, six tabs, and no exception. Triggered a live baseline run and confirmed the SVG trace, metrics, and frame control appeared; then triggered the all-controller comparison and confirmed the output table contained GP + Ensemble. No warnings or errors were logged. Test servers were stopped afterward.
- AppTest initially used a path relative to the test module and could not locate `app.py`; the test now resolves the project root explicitly.

## Final status and remaining work

- Completed and re-ran: `python run_experiments.py --stage all --quick --results-dir results` (successful) and `python -m pytest -q --basetemp .pytest-tmp` (33 passed).
- The status above was accurate when the earlier batch report was written. The full evaluation was subsequently completed; see “Final completion pass results” below and the full artifacts in `results-full/`.
- Instructor confirmation of the course AI-use policy remains important because the assignment requires student-authored submitted work and does not specify an AI policy.

### Completion and instructor-preparation work (2026-12-06)

This section records changes made during the final completion pass. It supplements the six implementation batches above and does not replace their historical quick-run records.

- **MAX_RED/MAX_GREEN precedence:** audited `GPController.decide` against the simulator's green-time override. Clarified that MAX_RED requests an overdue phase, while the simulator forces cyclic rotation at MAX_GREEN; the simulator wins if both are due. Updated the Blueprint and added direct threshold, coincident-boundary, and eventual-service tests.
- **Evaluation reporting:** fixed representative trace output so a single champion trace is not overwritten by later seeds; added a run-level result table and expanded computational-cost accounting for training/evolution, predictor fitting/inference, and test evaluation. The full workflow started before this patch was loaded; the final `evaluate` stage must be rerun from the completed training artifacts to materialize these reporting changes.
- **Dashboard:** added a quick/full results indicator and prefers the full result folder only when a full manifest and test output are present. Added an AppTest for the quick-run warning. Verified launch uses `python -m streamlit`, because the generated Windows launcher failed to resolve its script path in this environment.
- **Teaching materials:** created a 10-part Jupyter explainer with 32 instructor questions, a 12–15 minute instructor demo guide with 35 prepared Q&As, a live completion audit, a clean setup verification, a design rationale, and a report outline. Added assignment traceability and candidate bibliography to README.
- **Fresh environment:** made a separate clean copy and virtual environment, installed all declared requirements from the local uv cache, ran the suite and quick end-to-end workflow, and checked a real headless Streamlit health/API response. This verifies setup from locally cached packages, not a network-only installation.
- **Notebook:** installed the separately pinned notebook dependencies and executed all 13 code cells with the project Python 3 kernel. The run completed without cell errors and emitted five PNG plots and one SVG.
- **Full evaluation:** the full workflow completed in `results-full/` with four workers, preserving quick `results/`. All 60 test scenarios and three seeds per evolutionary method completed. The manifest records 3,869.3 seconds; the full test output was integrity-checked.
- **Statistical reporting:** added direct paired GP+Ensemble-vs-GP ablation contrasts and per-metric Holm correction across the four controller comparisons. Re-ran `evaluate` after these changes so the final `stat_tests.csv` and `report_tables.md` match current source.
- **Dashboard theme and status:** quick results have an explicit non-final warning; verified full results become the default and display success status. Changed theme primary from bright cyan to a darker teal (`#0e7490`) because white-on-cyan contrast was only 1.97:1; main/secondary body-text contrasts are 16.12:1 and 13.34:1.
- **Notebook:** all 13 code cells ran in the real Jupyter kernel against `results-full/`; zero cell errors, five PNG plots and one SVG output, and `full_ready=True`.
- **Final checks:** **37 tests passed in 22.26 s** after the last reporting change. The live Streamlit health endpoint returned `ok`; the agent API returned `ready`, showed the full-results banner, and exposed all six tabs. The server was stopped after verification.
- **Environment issue:** the workspace does not contain a `.git` repository, so there is no Git status or diff evidence. No source files outside the workspace were changed.

See `docs/PROJECT_COMPLETION_AUDIT.md` for the submission checklist and `docs/CLEAN_SETUP_VERIFICATION.md` for clean-install and notebook-kernel evidence.

## Final completion pass results (2026-12-06)

The 60-scenario full test produced 600 rows: Baseline 60 and each of GA, GP, and GP + Ensemble 180 rows (three run-best candidates). There were 60 unique test scenario IDs, 15 test-only `heavy_left` IDs, zero duplicate `(scenario_id, controller, run_seed)` keys, and no null or infinite numeric outcomes. The report contains 48 level/pattern/controller summary rows, 120 run-summary rows, 12 representative champion traces, and 21 figures.

Validation-selected test means were: Baseline 57.623 s average wait / 1.371 cost; GA 55.203 / 1.345; GP 27.390 / 0.663; GP + Ensemble 27.317 / 0.661. These are synthetic-simulator results, not field-performance claims. Under paired Wilcoxon tests with Holm correction per metric, GA wait improvement versus baseline (2.420 s, adjusted p=0.0433) remains significant, while GA cost improvement (0.0264, adjusted p=0.0668) does not. GP and GP + Ensemble each improve both wait and cost versus baseline (adjusted p=6.52e-11). The direct GP + Ensemble versus GP comparison shows no significant control difference: wait gain 0.0736 s (p=0.632) and cost gain 0.00241 (p=0.571).

The predictor test table reports HGB as the validation-selected individual (test MAE 2.1811); stacking test MAE is 2.1786, and the privileged Oracle reference is 1.9886. The tiny forecast-MAE reduction did not translate into a statistically measurable control improvement over GP in this test. Consult `docs/INSTRUCTOR_DEMO_GUIDE.md` for the measured summary and presentation cautions.

## Important student follow-up

The official assignment says submitted implementation, experiments, analysis, and report must be the student's own. Its AI-use policy is not specified in the provided assignment. Confirm that policy with the instructor and review/rewrite the analysis in the student's own words before submission. Verify each candidate reference against its original source. The full-results notebook has now completed in a real Jupyter kernel; review its saved figures and rendered outputs before presenting.

## Final submission preparation (2026-12-10)

- Replaced the main README with a submission-focused guide covering the project, simulator, controllers, predictor, metrics, full results, statistical limitations, computational cost, setup, notebook, dashboard, repository map, and assignment traceability. The README includes measured full-run results and explicitly avoids claiming that the small GP+Ensemble gain is significant.
- Added `.gitignore` rules for environments, Python/Jupyter caches, temporary verification folders, logs/PIDs, local secrets, and the course handout. Full `results-full/`, quick `results/`, and both saved model artifacts remain included.
- Added `requirements-notebook.txt` for separately pinned Jupyter support without expanding the core app dependencies.
- Executed the canonical teaching notebook in the project Python 3 kernel after enabling inline Matplotlib. All 13 code cells succeeded, with five PNG plots and one SVG. Kept an output-free source companion generated from the verified notebook source.
- Updated setup, instructor-demo, completion-audit, and implementation reports to reflect the actual kernel run.
- Changed the dashboard quick-results test to use the retained `results/` fixture rather than an ignored temporary directory.
- Final validation: `37 passed`; Markdown absolute-user-path scan and high-confidence credential-pattern scan reported no findings. Size review identified no individual artifact over 100 MB.
- Remaining external decision: choose GitHub visibility before creating the remote repository. The workspace did not previously contain Git metadata; local Git initialization and one prepared commit are part of this cleanup. `gh`/local Git credential-manager tooling was not found; the connected GitHub integration is available for GitHub account operations.
