# Reproduction guide

The Linux reference environment uses 64-bit CPython 3.12.16. Windows CI uses 64-bit CPython 3.12.10, the newest 3.12 Windows build in the GitHub Actions Python manifest for this release. The checkout audit requires the five packages in `requirements.txt`. Each published gain is measured against the benchmark named in its row.

## Run from a checkout

On Windows PowerShell, run these commands from the repository root.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -X utf8 reproduce.py --out reproduction
```

On Linux, run the same audit in a clean environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -X utf8 reproduce.py --out reproduction
```

| Output under `reproduction/` | Contents |
|---|---|
| `benchmarks.csv` | All eight model and benchmark RMSEs, gains, intervals, dates and counts |
| `sabr_classique.json` | Classical SABR controls on pairs with both dates in the chain sample |
| `selection_recalculee.json` | Recomputed quarterly decisions, dates and weights |
| `resultats/bartlett_1.csv`, `resultats/bartlett_2.csv` | Full Bartlett rankings by holding period |
| `resultats/resultats.json` | Both primary results, block-length sensitivities and joint threshold tests |
| `resultats/audit_grille.csv` | Retrospective scores and adjusted lower bounds for the candidate menu |

The audit checks counts, dates and ranks exactly. It checks the eight table rows against the reference to an absolute tolerance of 0.000005 basis points for RMSE and 0.000005 percentage points for gains and intervals. Trade-level cash flows are checked separately. A failed assertion or mismatched input digest stops the audit. [Reference table](study/results/benchmarks.csv) · [Source and input manifest](study/SHA256SUMS)

## Build and install the wheels

Use an active Python 3.12 environment and a C++17 compiler. On Windows use the Visual Studio C++ build tools with the Windows SDK. On Linux use GCC or Clang. The build produces the Python study wheel, a platform-specific CPU wheel, and both source distributions. The CI workflow builds both wheels on Linux and Windows.

```bash
python -m pip install -r requirements.txt -r requirements-build.txt
python -X utf8 build_wheels.py --dist dist_wheels
python -m pip install --no-index --find-links=dist_wheels --no-deps better-sabr-txo==0.10.0 better-sabr-txo-cpu==0.10.0
python -I -X utf8 -m better_sabr verifier
python -I -X utf8 -m better_sabr reproduce --out reproduction
```

The installed verifier loads the native library and exercises its numerical checks. The last command runs the same eight-row audit from the installed distribution. The study and CPU wheels are built from source for the machine that runs the command.

## Replay published positions against exchange prices

With the wheels installed, download the pinned monthly CSVs and check their SHA-256 digests. The following commands require access to TAIFEX or an existing complete cache.

```bash
python -I -X utf8 -m better_sabr telecharger --debut 201901 --fin 202612 --cache cache_taifex
python -I -X utf8 -m better_sabr positions --cache cache_taifex --out raw_replay
```

This replay uses 192 monthly files. It reconstructs entry and exit quotes, the entry forward, option fees and futures cash flows for the published positions. It compares the monthly price fingerprints, verifies the realized errors and checks five headline statistics per horizon to six decimal places. The Linux reference run verified all 192 files and reproduced the reported RMSEs, gains and interval endpoints to six decimal places. The maximum absolute difference in realized portfolio error was below 0.000000001 bp at each horizon. The Bartlett losses in this replay are the archived daily sums. [Raw replay output](checks/positions_taifex.json) For a shorter run, download one entry month and the following month, then pass `--mois YYYYMM` to `positions`.

## Refit the model and the 123 comparators

The full market run rebuilds panels, candidate fits, quarterly choices and Bartlett losses from 504 monthly CSV files, beginning in January 2006. It scores locally recomputed holdings under the published quarterly choices and reports differences in independently refitted choices. Use a fresh output directory for each independent run.

```bash
python -I -X utf8 -m better_sabr marche --cache cache_taifex --out refit --jobs 4
```

Inspect `refit/verification_marche.json`. Exit code 0 means the numerical comparisons met their tolerances. Exit code 2 means the run produced results with numerical differences. A Windows market refit preserved both Bartlett rankings but exceeded the daily tolerances in 2,744 of 224,844 comparisons at one session and 2,807 of 212,913 at two sessions. The raw replay at fixed positions reproduced both RMSEs, both gains and the interval endpoints to six decimals. The repository’s offline audit uses the frozen inputs so these two types of reproduction can be evaluated separately.
