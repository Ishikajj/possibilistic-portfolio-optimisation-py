# Possibilistic Portfolio Optimisation

Repository for the final year project on possibilistic portfolio optimisation in Python.

---

## Overview

Standard Bayesian model averaging (BMA) treats uncertainty over *which model is correct* the same way it treats uncertainty over *returns* — as a probability. This project tries to change that by using possibility theory to quantify knowledge based uncertainty. While portfolio returns are genuinely random, our ignorance of the best model is not a matter of chance: it reflects a state of knowledge, not a frequency. Possibility theory provides a cleaner language for that kind of uncertainty.

The project implements a possibilistic analogue of BMA over Normal-Inverse-Wishart (NIW) model pools. The key change is replacing the probabilistic normalisation constant (a sum / integral) with a supremum, yielding possibility distributions instead of probability distributions. The models are then pooled geometrically, weighted by their possibilities (plain possibility weighting, the default), and the pooled forecast goes to Markowitz. Three necessity-based weighting schemes (masked, power, exponential) are available as an option. The possibilistic approach is evaluated against BMA and a set of classical benchmarks across 20 Kenneth French daily return datasets.

---

## Getting started

### 1. Environment

Dependencies are declared in `pyproject.toml`. Install with `uv`:

```bash
uv sync
```

**PyTorch (optional):** only needed for the necessity schemes on a GPU (`--necessity` with `device="cuda"`). The default run doesn't compute necessity, and necessity on CPU uses `joblib`. To install PyTorch, match your CUDA version following [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

### 2. Datasets

Download the daily return files you want from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) and place them in the `datasets/` directory alongside `F-F_Research_Data_Factors_daily.csv` (also from the same library — needed for the risk-free rate). Note that `datasets/` is not inside this repository — it sits as a sibling folder alongside the cloned repo in your local project directory.

### 3. Run the pipeline

Paths and default settings live in `src/possibilistic_portfolio/config.py`:

- `FRENCH_PORTFOLIO_FILES` lists the Kenneth French CSV files to run (looked up in `DATASETS_DIR`), with their names in Table 1.
- `START_DATE` / `END_DATE` set the date window of the Kenneth French runs (`END_DATE = None`: up to the last date in the files).
- `RUN_ALGORITHMS` selects the algorithms (`None` = all).
- `RESULTS_DIR` is the default run folder (`results/`).
- The algorithm defaults (burn-in, windows, model-pool sizes, risk aversion, `USE_NECESSITY`, ...) are the run settings (`pipeline_wrapper.RunSettings`).

Run every algorithm on the Kenneth French datasets, into a new run folder (one folder per run, named by date or purpose):

```bash
uv run python -m possibilistic_portfolio.pipeline_wrapper --out results_2026-12-09               # ~20 min for the 20 datasets
uv run python -m possibilistic_portfolio.pipeline_wrapper --out results_2026-12-09 --simulated   # ~7 min, simulated datasets
```

Options (`--help` lists them all):

| Option | Effect |
|---|---|
| `--out <folder>` | Run folder (default `results/`), relative to `dev/` |
| `--algorithms <names>` | Only these algorithms, e.g. `--algorithms bayesian_averaging possibilistic` (overrides `RUN_ALGORITHMS`) |
| `--simulated` | Simulated datasets instead of Kenneth French |
| `--resume` | Continue a run that stopped (crash, Ctrl-C) in the same `--out` |
| `--necessity` | Also run the three necessity schemes (slow: ~90 min per dataset) |
| `--merge-threshold H` | Merge similar models (Hellinger distance below H; the FYP used 0.15; ~3 min per dataset) |

Each dataset gets its own folder (e.g. `results_2026-12-09/10_Industry_Portfolios_Daily_value_weighted/`) with the portfolio weights (`<algo>_weights.csv`, `<algo>_longonly_weights.csv`), the forecasts (`<algo>_predictive.npz`) and the returns (`returns.csv`, `rf.csv`). The run folder also gets:

- `config.json`: the settings used and, per call, the code version (git commit), the datasets and algorithms, which ones finished or failed, and the duration.
- `run.log`: the log with timestamps, including warnings and the time each algorithm took.

An algorithm that fails is logged with its traceback and the run continues; the end of the log lists every failure. Existing results are never overwritten. With `--resume`, datasets and algorithms already done are skipped. A run folder made with other settings raises an error instead of mixing them.

### 4. Evaluate

Run this after the pipeline, once per run folder:

```bash
uv run python -m possibilistic_portfolio.evaluation_pipeline results_2026-12-09
```

It writes into each dataset folder: `scalars.csv` (Sharpe, certainty equivalent, log-likelihood, Mahalanobis, turnover; one row per strategy), `rolling_sharpe.csv`, `log_likelihood.csv` and `mahalanobis.csv`. It is safe to repeat: the four files are recomputed from the saved weights.

### 5. Reproduce an earlier run

Every run's `config.json` records what produced it:

```bash
python3 -m json.tool results_2026-11-20/config.json | less    # "settings" and, under "calls", "code" = the git commit
git show 7f4dbcf:src/possibilistic_portfolio/config.py         # config.py as it was at that commit
```

To rerun it, check that commit out in a separate folder (a worktree, so your current branch is untouched):

```bash
git worktree add ../repro 7f4dbcf
cd ../repro && uv sync
uv run python -m possibilistic_portfolio.pipeline_wrapper --out results_repro   # plus the flags the run used
git worktree remove ../repro                                                    # afterwards
```

Settings with a flag (`--necessity`, `--merge-threshold`, `--algorithms`) go on the command line. Every other value in `"settings"` (`burn_in`, `theta`, `possibilistic_max_models`, ...) must match `config.py` at that commit; if it doesn't, edit `config.py` in the worktree. Two limits:
- If `"code"` says `+ uncommitted changes`, the code differed from the commit and an exact rerun isn't possible.
- The Kenneth French files are updated and revised over time. A rerun on newer downloads has more days and can differ slightly; pin `END_DATE` to the original run's last date.

### 6. Notebooks

| Notebook | What it shows | Reads | Needs step 4 |
|---|---|---|---|
| `analysis.ipynb` | Main results: theory overview, predictive performance, portfolio outcomes. **Best entry point.** | `results_2026-11-20` | yes |
| `research/transaction_costs/transaction_costs.ipynb` | Net-of-cost Sharpe / CEQ, break-even and cross-over costs | `results_2026-11-20` | no |
| `research/alpha_decay/alpha_decay.ipynb` | Why every strategy's Sharpe ratio falls after 2000 | `results_2026-11-20` | no |
| `research/predictive_diagnostics/predictive_diagnostics.ipynb` | Predicted means and variances per dataset | `results_2026-11-20` | yes |
| `research/merge_ablation/merge_ablation.ipynb` | Merging on vs off (why it's off by default) | `results_2026-11-19`, `results_merge0.10`, `results_merge0.15` | yes |

`analysis.ipynb` is at the top of the repo; the other notebooks are in `research/<topic>/`, one folder per question. Each notebook names its run folder in the first code cell (`RESULTS_DIR` / `RUN`); change that line to read another run.

**In VS Code:** open the notebook, click **Select Kernel** (top right) → **Python Environments** → **`.venv` (Python 3.13)**, the one inside `dev/`. Then **Run All**.
- Don't select the system Python, Homebrew, conda/base or "Existing Jupyter Server": they don't have the package installed, and imports fail.
- If VS Code offers to install `ipykernel`, the wrong environment is selected. `.venv` already has it (`uv sync`).

**From the terminal** (runs every cell and saves the outputs into the notebook):

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace research/transaction_costs/transaction_costs.ipynb
```

`--with nbconvert` adds nbconvert for this one command without adding it to the project.

---

## Codebase

### Core algorithms

| File | Role |
|---|---|
| `possibilistic_bayesian.py` | Main possibilistic model-averaging engine — supremum normalisation, NIW updates, geometric aggregation, weighting schemes |
| `bayesian_averaging.py` | Probabilistic BMA baseline — same NIW pool structure, sum normalisation |
| `niw.py` | What the two methods share: newborn prior, NIW update, burn-in, top-models selection for pruning |
| `faster_necessity.py` | Optional: parallelised necessity score computation (joblib + optional GPU) for the masked / power / exp schemes — computationally heavy |

### Benchmarks and helpers

| File | Role |
|---|---|
| `alternative_investment_rules.py` | Benchmark forecasts (predictive moments): historical expanding, rolling window, Jorion Bayes-Stein, Kan-Zhou three-fund |
| `weight_rules.py` | Everything that makes weights: Markowitz (unconstrained, long-only) from any forecast, and the weight-only benchmarks 1/N, market, minimum variance |
| `portfolio_evaluation_functions.py` | Sharpe, rolling Sharpe, portfolio returns, certainty equivalent |
| `distribution_evaluation_functions.py` | Log-likelihood and Mahalanobis distance of the realised returns under each forecast (scored as a Gaussian) |
| `predictive.py` | The forecast format every algorithm returns and its file format; timing convention |
| `research/predictive_diagnostics/predictive_diagnostics.ipynb` | Exploratory file for result synthesis |

### Pipeline

| File | Role |
|---|---|
| `pipeline_wrapper.py` | Top-level orchestration — runs all (or selected) algorithms across all datasets, saves outputs |
| `run_record.py` | What a run writes about itself in its folder: `config.json` (settings, what finished; used by `--resume`) and `run.log` |
| `evaluation_pipeline.py` | Loads saved outputs, computes all performance metrics, writes summary CSVs |
| `data_input.py` | Kenneth French CSV loading, excess-return construction, date slicing |

---

## Notes

- Runtime: with the defaults the possibilistic method takes about 20 seconds per dataset (~11 600 trading days, 11 assets, laptop CPU). Merging similar models (off by default; `merge_threshold`) makes it about 3 minutes, and `--necessity` roughly 90 minutes. The main controls are `max_models` (pruning) and, when merging is on, `merge_threshold` / `nu_bandwidth`.
- `pipeline_wrapper.py` and `evaluation_pipeline.py` are designed to be run in sequence; the evaluation step expects the folder structure that the pipeline step produces.
- The code is an installable package (`src/possibilistic_portfolio/`, installed by `uv sync`). Import modules as `from possibilistic_portfolio import possibilistic_bayesian`; all paths come from `config.py`, so scripts work from any directory.
- Tests: `uv run pytest`.
