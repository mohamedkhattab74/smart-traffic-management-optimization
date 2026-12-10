# Setup and Verification Evidence

Status: **Application setup and full notebook execution passed.** The app dependency set was installed into an isolated environment using the local package cache because outbound PyPI access was blocked. Notebook dependencies are optional and listed separately in `requirements-notebook.txt`.

## Isolated application setup

A temporary clean project copy and virtual environment were created without reusing the project environment. The copy included the source, tests, README, requirements, Streamlit config, and Blueprint. The temporary copy was removed during submission cleanup after its verification evidence was recorded.

| Check | Result |
|---|---|
| Fresh virtual environment | Created with Python 3.13.16. The host interpreter had no pip; `uv pip` was used to install into the virtual environment. |
| Online dependency install | Blocked by sandbox network policy; no successful network install is claimed. |
| Offline dependency install | Resolved and installed 51 packages from the workspace cache; `requirements.txt` was unchanged. |
| First clean pytest attempt | 35 passed, 1 failed because the curated copy omitted the Blueprint that a semantic regression test reads. This was a verification-copy issue. |
| Corrected clean pytest | Blueprint and assignment handout were added to the temporary check copy; **36 tests passed in 31.71 seconds**. |
| Clean quick workflow | `run_experiments.py --stage all --quick --results-dir results` completed successfully in about 85 seconds and generated the expected smoke-run artifacts. |
| Missing-results dashboard | Headless server health returned `ok`; the Streamlit agent API returned `ready`, six tabs, missing-results instructions, and no exception. Server stopped afterward. |
| Current workspace test suite | **37 tests passed** after final source/reporting changes. |

## Jupyter notebook

`requirements-notebook.txt` contains pinned notebook dependencies separately from the app requirements. The installed project `python3` kernel was used to execute all 13 code cells of the full-results notebook in order. Execution completed without cell errors, and `full_ready=True`; results, plots, SVG output, and final integrity checks were emitted into the executed notebook.

The kernel emitted environment warnings about Windows event-loop compatibility and permission to write IPython profile files outside the project. These did not result in notebook cell errors. The executed notebook output was checked to ensure it does not contain the developer machine's absolute project path.

The optional notebook dependency file was matched to the working kernel's package versions. A separate clean-cache installation of those optional notebook dependencies was not performed; the isolated clean setup check covered the app requirements, while the real kernel execution used the project environment.

## Dashboard launch

The reliable command on this Windows host is:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

The generated `streamlit.exe` launcher failed with `uv trampoline failed to canonicalize script path`, so README instructions use `python -m streamlit`. A live run with the full results returned health `ok`, agent API `ready`, the full-evaluation banner, and all six tabs. The verification server was stopped afterward.

## Environment notes

- The project requires Python 3.11 or newer. The host's interpreter is 3.13.16.
- A normal Python installation with pip can follow the README's standard Windows setup commands.
- The app runtime does not require Jupyter; install `requirements-notebook.txt` only when using the teaching notebook.
- The local workspace is not a Git repository until submission preparation initializes it.
