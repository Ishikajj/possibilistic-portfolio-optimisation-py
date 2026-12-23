"""Pipeline wrapper: runs the algorithms on one dataset and loops over
datasets.

Public entry points
-------------------
calculate_all_functions_perdatasets(dataset, dataset_name, *, settings, algorithms)
    Run the algorithms in ``ALGORITHMS`` (all, or the named ones) on one
    prepared returns DataFrame and save their outputs.

call_all_datasets(portfolios_paths, ...)
    Loop over Kenneth French CSV files, running two passes each (value- and
    equal-weighted blocks).

call_all_simulated_datasets(sim_data_dir, sim_files, ...)
    Loop over pre-generated simulated dataset CSVs (produced by
    simulated_datasets.generate_and_save_sim_datasets).

Run settings travel as one ``RunSettings`` object (defaults from config.py).
Two kinds of algorithm, each in its own table with the settings it takes:
``WEIGHT_RULES`` (1/N, market, minimum variance) give weights directly;
``FORECASTERS`` give a forecast (predictive moments; possibilistic one per
weighting scheme), and the pipeline turns every forecast into weights with
each rule in ``PORTFOLIO_RULES`` (Markowitz unconstrained and long-only,
weight_rules). ``ALGORITHMS`` is both tables, in run order.

Run folders: ``output_dir`` is one run, with one sub-folder per dataset, a
``config.json`` (settings, what finished) and a ``run.log``; see
run_record.py. Past results are never overwritten: a dataset folder that
already exists, or a run folder made with other settings, raises.
``resume=True`` (``--resume``) continues a stopped run in the same folder:
datasets already done are skipped, and in a half-finished dataset only the
algorithms not done yet run (the files of finished algorithms are never
touched). An algorithm that fails is logged with its traceback; the others
still run, and the end of the run lists the failures.

Command line (``--help`` for the options)::

    uv run python -m possibilistic_portfolio.pipeline_wrapper
    uv run python -m possibilistic_portfolio.pipeline_wrapper --simulated \
        --out results_new --algorithms bayesian_averaging possibilistic
    uv run python -m possibilistic_portfolio.pipeline_wrapper --out results_new \
        --resume        # continue after a crash / Ctrl-C
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from possibilistic_portfolio import bayesian_averaging, possibilistic_bayesian
from possibilistic_portfolio.alternative_investment_rules import (
    historical_expanding_forecast,
    jorion_bayes_stein_forecast,
    kan_zhou_three_fund_forecast,
    rolling_window_forecast,
)
from possibilistic_portfolio.config import (
    BAYESIAN_MAX_MODELS,
    BAYESIAN_PRUNE_THRESHOLD,
    BURN_IN,
    DATASETS_DIR,
    END_DATE,
    FRENCH_PORTFOLIO_FILES,
    K_NEIGHBOURS,
    KEEP_NEWEST,
    MERGE_THRESHOLD,
    NECESSITY_DEVICE,
    NECESSITY_ETA,
    NECESSITY_GAMMA,
    NECESSITY_N_JOBS,
    NU_BANDWIDTH,
    PERIODS_UNTIL_INVESTMENT,
    POSSIBILISTIC_MAX_MODELS,
    RESULTS_DIR,
    RF_PATH,
    ROLLING_WINDOW_LONG,
    ROLLING_WINDOW_SHORT,
    ROOT,
    RUN_ALGORITHMS,
    SIM_DATA_DIR,
    START_DATE,
    THETA,
    USE_NECESSITY,
)
from possibilistic_portfolio.data_input import (
    load_excess_returns,
    prepare_returns,
)
from possibilistic_portfolio.predictive import save_predictive
from possibilistic_portfolio.run_record import RunRecord, duration, run_log
from possibilistic_portfolio.simulated_datasets import DGPS, sim_paths
from possibilistic_portfolio.weight_rules import (
    equal_weights,
    market_weights,
    markowitz_long_only,
    markowitz_unconstrained,
    minimum_variance_weights,
)

# by name, not __name__: run with `python -m`, __name__ is "__main__"
log = logging.getLogger("possibilistic_portfolio.pipeline_wrapper")


# ── Settings and output types ────────────────────────────────────────────────


@dataclass(frozen=True)
class RunSettings:
    """Settings of one pipeline run. Defaults come from config.py (the
    values of the FYP runs). Change one with e.g. ``RunSettings(theta=2.0)``.
    """

    burn_in: int = BURN_IN
    periods_until_investment: int = PERIODS_UNTIL_INVESTMENT
    theta: float = THETA
    rolling_window_long: int = ROLLING_WINDOW_LONG
    rolling_window_short: int = ROLLING_WINDOW_SHORT
    keep_newest: bool = KEEP_NEWEST  # pruning keeps the newborn (both methods)
    bayesian_max_models: int = BAYESIAN_MAX_MODELS
    bayesian_prune_threshold: float = BAYESIAN_PRUNE_THRESHOLD
    possibilistic_max_models: int = POSSIBILISTIC_MAX_MODELS
    merge_threshold: float | None = MERGE_THRESHOLD  # None = no merging
    nu_bandwidth: int = NU_BANDWIDTH
    k_neighbours: int = K_NEIGHBOURS
    necessity: bool = USE_NECESSITY  # also run masked / power / exp
    gamma: float = NECESSITY_GAMMA
    eta: float = NECESSITY_ETA
    device: str = NECESSITY_DEVICE
    n_jobs: int = NECESSITY_N_JOBS  # necessity workers on CPU

    @property
    def start(self) -> int:
        """First row with weights, for every strategy (``burn_in`` is also
        passed to the averaging methods, which use it to set their prior)."""
        return self.burn_in + self.periods_until_investment


@dataclass
class AlgorithmRun:
    """What one algorithm produces, by file prefix: forecasts (saved as
    ``<prefix>_predictive.npz``, plus ``<prefix>_<suffix>.csv`` for every
    rule in PORTFOLIO_RULES), weights of a weight-only rule (saved as
    ``<prefix>_weights.csv``), and extra tables (saved as ``<stem>.csv``)."""

    forecasts: dict[str, dict] = field(default_factory=dict)
    weights: dict[str, pd.DataFrame] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


class AlgorithmsFailed(RuntimeError):
    """Raised by ``calculate_all_functions_perdatasets`` after it ran every
    algorithm, if some failed: ``failed`` = name -> error. The others'
    outputs are saved in ``folder``; the failed ones have no files."""

    def __init__(self, folder: Path, failed: dict[str, str]) -> None:
        self.folder, self.failed = folder, failed
        super().__init__(
            f"{folder.name}: {len(failed)} algorithm(s) failed: "
            + "; ".join(f"{name}: {err}" for name, err in failed.items())
        )


# ── The algorithms ────────────────────────────────────────────────────────────

# Name -> (function, the settings it takes besides `start`), in run order.
# Every function is (returns_df, *, start, ...). Select with
# ``algorithms=[...]``; to add an algorithm, add an entry.

# Weight-only rules: give weights directly (DataFrame like the returns).
WEIGHT_RULES: dict[
    str, tuple[Callable[..., Any], Callable[[RunSettings], dict]]
] = {
    "equal_weight": (equal_weights, lambda s: {}),
    "market_weight": (market_weights, lambda s: {}),
    "minimum_variance": (
        minimum_variance_weights,
        lambda s: {"window": s.rolling_window_long},
    ),
}

# Forecasters: give a forecast dict (possibilistic: (diagnostics,
# {scheme: forecast}), see _run_algorithm); weights come from PORTFOLIO_RULES.
FORECASTERS: dict[
    str, tuple[Callable[..., Any], Callable[[RunSettings], dict]]
] = {
    "historical_expanding": (historical_expanding_forecast, lambda s: {}),
    "rolling_window_long": (
        rolling_window_forecast,
        lambda s: {"window": s.rolling_window_long},
    ),
    "rolling_window_short": (
        rolling_window_forecast,
        lambda s: {"window": s.rolling_window_short},
    ),
    "jorion_bayes_stein": (
        jorion_bayes_stein_forecast,
        lambda s: {"window": s.rolling_window_long},
    ),
    "kan_zhou_three_fund": (
        kan_zhou_three_fund_forecast,
        lambda s: {"window": s.rolling_window_long},
    ),
    "bayesian_averaging": (
        bayesian_averaging.run_core,
        lambda s: {
            "burn_in": s.burn_in,
            "max_models": s.bayesian_max_models,
            "prune_threshold": s.bayesian_prune_threshold,
            "keep_newest": s.keep_newest,
        },
    ),
    "possibilistic": (
        possibilistic_bayesian.run_core,
        lambda s: {
            "burn_in": s.burn_in,
            "max_models": s.possibilistic_max_models,
            "keep_newest": s.keep_newest,
            "merge_threshold": s.merge_threshold,
            "nu_bandwidth": s.nu_bandwidth,
            "k_neighbours": s.k_neighbours,
            "necessity": s.necessity,
            "gamma": s.gamma,
            "eta": s.eta,
            "device": s.device,
            "n_jobs": s.n_jobs,
        },
    ),
}

# Every algorithm, in run order (weight-only rules first).
ALGORITHMS = {**WEIGHT_RULES, **FORECASTERS}

# Applied to every forecast: file suffix -> rule (forecast, returns_df, *,
# start, theta) -> weights. theta (risk aversion) is only used here.
PORTFOLIO_RULES: dict[str, Callable[..., pd.DataFrame]] = {
    "weights": markowitz_unconstrained,
    "longonly_weights": markowitz_long_only,
}


def _run_algorithm(
    name: str, returns_df: pd.DataFrame, settings: RunSettings
) -> AlgorithmRun:
    """Run one algorithm from ALGORITHMS with its settings."""
    if name == "market_weight" and "Mkt-RF" not in returns_df.columns:
        return AlgorithmRun({})  # e.g. simulated data: no market column
    fn, settings_for = ALGORITHMS[name]
    result = fn(returns_df, start=settings.start, **settings_for(settings))
    if name in WEIGHT_RULES:
        return AlgorithmRun(weights={name: result})
    if name == "possibilistic":
        # (diagnostics, {scheme: forecast}): one strategy per weighting scheme
        # ("plain"; with settings.necessity also masked / power / exp)
        diag_df, forecasts = result
        return AlgorithmRun(
            forecasts={f"possibilistic_{s}": f for s, f in forecasts.items()},
            tables={"possibilistic_diagnostics": diag_df},
        )
    return AlgorithmRun(forecasts={name: result})


def _select_algorithms(algorithms: Sequence[str] | None) -> list[str]:
    """Names from ALGORITHMS in run order (``None`` = all). Unknown names
    raise, listing what is available."""
    if algorithms is None:
        return list(ALGORITHMS)
    unknown = [a for a in algorithms if a not in ALGORITHMS]
    if unknown:
        raise ValueError(
            f"Unknown algorithms {unknown}; available: {list(ALGORITHMS)}"
        )
    return [a for a in ALGORITHMS if a in algorithms]


# ── Public API ────────────────────────────────────────────────────────────────


def calculate_all_functions_perdatasets(
    dataset: pd.DataFrame,
    dataset_name: str,
    *,
    settings: RunSettings | None = None,
    algorithms: Sequence[str] | None = None,
    output_dir: Path | str | None = None,
    resume_done: Collection[str] | None = None,
    on_done: Callable[[str], None] | None = None,
) -> Path:
    """Run the algorithms on one dataset and save every output.

    Writes into ``<output_dir>/<dataset_name>/``: ``returns.csv``, and for
    each strategy ``<strategy>_weights.csv``; predictive strategies also
    ``<strategy>_predictive.npz`` (forecast + index) and
    ``<strategy>_longonly_weights.csv``; the possibilistic run also
    ``possibilistic_diagnostics.csv``.

    Parameters
    ----------
    dataset : numeric returns, no RF column; indexed by Date for real data
        (row numbers for simulated data). The index is carried to every output.
    dataset_name : output sub-folder name.
    settings : run settings (``None`` = ``RunSettings()``, the config.py
        defaults).
    algorithms : names from ``ALGORITHMS`` to run (``None`` = all), always in
        registry order. Unknown names raise.
    output_dir : root folder for the dataset folder (default: current working
        directory).
    resume_done : continue in an existing dataset folder (resume): these
        algorithms are done and are neither run nor touched. Its
        ``returns.csv`` must equal this dataset. ``None`` = a new folder.
    on_done : called with an algorithm's name once its outputs are saved.

    Returns the dataset folder. Raises FileExistsError if it already exists
    and ``resume_done`` is None (results are never overwritten; choose
    another ``output_dir``, or resume). An
    algorithm that fails is logged and the others still run; at the end
    ``AlgorithmsFailed`` is raised, listing the failed ones.
    """
    settings = RunSettings() if settings is None else settings
    names = _select_algorithms(algorithms)

    base = Path(output_dir) if output_dir is not None else Path.cwd()
    folder = base / dataset_name
    if folder.exists() and resume_done is None:
        raise FileExistsError(
            f"{folder} already exists; results are never overwritten. "
            "Run into a new output folder, or resume."
        )
    folder.mkdir(parents=True, exist_ok=True)

    returns_df = dataset.copy()
    returns_path = folder / "returns.csv"
    if returns_path.exists():  # resuming: must be the same data
        if returns_path.read_text() != returns_df.to_csv():
            raise ValueError(
                f"{returns_path} differs from this dataset (other data or "
                "date window?); can't resume into it"
            )
    else:
        returns_df.to_csv(returns_path)

    done = set(resume_done or ())
    if done & set(names):
        log.info(
            "[%s] resuming; already done: %s",
            dataset_name,
            ", ".join(n for n in names if n in done),
        )
    failed: dict[str, str] = {}
    for name in names:
        if name in done:
            continue
        log.info("[%s] %s ...", dataset_name, name)
        started = time.perf_counter()
        try:
            run = _run_algorithm(name, returns_df, settings)
            _save_run(folder, run, returns_df, settings)
        except Exception as exc:  # logged + raised below; the rest still run
            log.exception(
                "[%s] %s FAILED after %s",
                dataset_name,
                name,
                duration(time.perf_counter() - started),
            )
            failed[name] = f"{type(exc).__name__}: {exc}"
            continue
        log.info(
            "[%s] %s done in %s",
            dataset_name,
            name,
            duration(time.perf_counter() - started),
        )
        if on_done is not None:
            on_done(name)
    if failed:
        raise AlgorithmsFailed(folder, failed)
    log.info("[%s] all outputs saved to %s", dataset_name, folder)
    return folder


def _save_run(
    folder: Path,
    run: AlgorithmRun,
    returns_df: pd.DataFrame,
    settings: RunSettings,
) -> None:
    """Save one algorithm's outputs into the dataset folder: weights of a
    weight-only rule; each forecast (``<prefix>_predictive.npz``) and the
    weights of every rule in PORTFOLIO_RULES applied to it; tables. CSVs are
    indexed like the returns."""
    for prefix, weights in run.weights.items():
        weights.to_csv(folder / f"{prefix}_weights.csv")
    for prefix, forecast in run.forecasts.items():
        save_predictive(folder, prefix, forecast)
        for suffix, rule in PORTFOLIO_RULES.items():
            weights = rule(
                forecast, returns_df, start=settings.start, theta=settings.theta
            )
            weights.to_csv(folder / f"{prefix}_{suffix}.csv")
    for stem, table in run.tables.items():
        table.to_csv(folder / f"{stem}.csv")


# One dataset of a run: (name, prepared returns, its rf.csv).
Dataset = tuple[str, pd.DataFrame, pd.DataFrame]


def _run_datasets(
    loaded: Iterable[Dataset],
    *,
    output_dir: Path | str | None,
    settings: RunSettings | None,
    algorithms: Sequence[str] | None,
    resume: bool,
    **call: Any,
) -> list[Path]:
    """The loop over datasets, for real and simulated data: per dataset the
    algorithms, then ``rf.csv`` (for the CEQ), then its entry in config.json.
    ``loaded`` is read one at a time, inside the run log. ``call``: what
    config.json records about this call. Returns the dataset folders."""
    settings = RunSettings() if settings is None else settings
    names = _select_algorithms(algorithms)
    base = Path(output_dir) if output_dir is not None else Path.cwd()
    record = RunRecord(
        base,
        {**asdict(settings), "start": settings.start},
        resume=resume,
        **call,
        algorithms=names,
    )
    folders: list[Path] = []
    with run_log(base):
        log.info("Run folder %s (settings: config.json)", base)
        for dataset_name, returns_df, rf in loaded:
            folder = base / dataset_name
            folders.append(folder)
            done = None
            if record.done is not None:
                done = record.done.get(dataset_name, set())
                if set(names) <= done and (folder / "rf.csv").exists():
                    log.info(
                        "[%s] already done, skipped (resume)", dataset_name
                    )
                    continue
            started = time.perf_counter()
            failed: dict[str, str] = {}
            try:
                calculate_all_functions_perdatasets(
                    returns_df,
                    dataset_name,
                    settings=settings,
                    algorithms=algorithms,
                    output_dir=base,
                    resume_done=done,
                    on_done=partial(record.algorithm_done, dataset_name),
                )
            except AlgorithmsFailed as exc:
                failed = exc.failed
            rf.to_csv(folder / "rf.csv", index=False)
            record.dataset_done(dataset_name, failed)
            log.info(
                "[%s] dataset done in %s",
                dataset_name,
                duration(time.perf_counter() - started),
            )
        record.end()
    return folders


def call_all_datasets(
    portfolios_paths: Sequence[Path | str],
    risk_free_path: Path | str = RF_PATH,
    start_date: str | None = START_DATE,
    end_date: str | None = END_DATE,
    output_dir: Path | str | None = None,
    *,
    settings: RunSettings | None = None,
    algorithms: Sequence[str] | None = None,
    resume: bool = False,
) -> list[Path]:
    """Run the pipeline on every Kenneth French dataset in two passes.

    For each path in ``portfolios_paths`` the file is read twice: the
    value-weighted block (folder ``<stem>_value_weighted``), then the
    equal-weighted block (folder ``<stem>_equal_weighted``). Other tables in
    the file (e.g. "Number of Firms in Portfolios") are ignored.

    In both passes the excess-returns preparation (subtract RF, slice dates,
    drop non-numeric columns) is applied before handing the data to
    ``calculate_all_functions_perdatasets``. A path that doesn't exist raises
    before anything runs (a typo shouldn't cost a dataset); a file that exists
    but isn't a Kenneth French table file is skipped with a warning.

    Parameters
    ----------
    portfolios_paths : paths to Kenneth French multi-table CSV files.
    risk_free_path : Fama-French factors CSV with the ``RF`` column.
    start_date, end_date : date window (``None`` = no bound).
    output_dir : root folder for the dataset folders (default: current
        working directory).
    settings, algorithms : passed to ``calculate_all_functions_perdatasets``.
    resume : continue a stopped run in ``output_dir`` (same settings): skip
        what config.json lists as done, run the rest.

    Returns one folder per (dataset, weighting) that ran.
    """
    paths = [Path(p) for p in portfolios_paths]
    missing = [str(p) for p in [*paths, Path(risk_free_path)] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Input files not found: {missing}")
    return _run_datasets(
        _french_datasets(paths, risk_free_path, start_date, end_date),
        output_dir=output_dir,
        settings=settings,
        algorithms=algorithms,
        resume=resume,
        data="real",
        datasets=[p.stem for p in paths],
        start_date=start_date,
        end_date=end_date,
    )


def _french_datasets(
    paths: Sequence[Path],
    risk_free_path: Path | str,
    start_date: str | None,
    end_date: str | None,
) -> Iterator[Dataset]:
    for p in paths:
        for weighting in ("value", "equal"):
            dataset_name = f"{p.stem}_{weighting}_weighted"
            log.info("Dataset %s (file %s)", dataset_name, p.name)
            try:
                excess_df = load_excess_returns(
                    portfolios_path=p,
                    risk_free_path=risk_free_path,
                    weighting=weighting,
                    start_date=start_date,
                    end_date=end_date,
                )
            except ValueError as exc:  # not a French table file
                log.warning(
                    "Could not load the %s block from %s, skipped: %s",
                    weighting,
                    p.name,
                    exc,
                )
                continue
            # returns indexed by Date; RF on the same dates (CEQ by date)
            yield (
                dataset_name,
                prepare_returns(excess_df),
                excess_df[["Date", "RF"]],
            )


def call_all_simulated_datasets(
    sim_data_dir: Path | str,
    sim_files: list[tuple[str, str, str]],
    output_dir: Path | str | None = None,
    *,
    settings: RunSettings | None = None,
    algorithms: Sequence[str] | None = None,
    resume: bool = False,
) -> list[Path]:
    """Run the pipeline on saved simulated datasets.

    Loads portfolio CSVs and their paired RF CSVs from ``sim_data_dir``
    (written by ``simulated_datasets.generate_and_save_sim_datasets``).
    Data is already excess returns in decimals. The RF CSV is copied into
    each output folder so the evaluation pipeline can compute CEQ. Missing
    files are skipped with a warning.

    Parameters
    ----------
    sim_data_dir : folder with the saved CSVs.
    sim_files : one ``(dataset_name, portfolio_filename, rf_filename)`` per DGP.
    output_dir : root folder for the dataset folders.
    settings, algorithms : passed to ``calculate_all_functions_perdatasets``.
    resume : continue a stopped run in ``output_dir`` (same settings): skip
        what config.json lists as done, run the rest.
    """
    sim_data_dir = Path(sim_data_dir)
    return _run_datasets(
        _simulated_datasets(sim_data_dir, sim_files),
        output_dir=output_dir,
        settings=settings,
        algorithms=algorithms,
        resume=resume,
        data="simulated",
        datasets=[name for name, _, _ in sim_files],
        files=[port_file for _, port_file, _ in sim_files],
    )


def _simulated_datasets(
    sim_data_dir: Path, sim_files: list[tuple[str, str, str]]
) -> Iterator[Dataset]:
    for dataset_name, port_file, rf_file in sim_files:
        port_path = sim_data_dir / port_file
        rf_path = sim_data_dir / rf_file
        missing = [p for p in (port_path, rf_path) if not p.exists()]
        if missing:
            log.warning(
                "%s not found, %s skipped. Run "
                "simulated_datasets.generate_and_save_sim_datasets() "
                "first.",
                missing[0],
                dataset_name,
            )
            continue
        log.info("Simulation %s", dataset_name)
        df = pd.read_csv(port_path)
        assets = [c for c in df.columns if c.startswith("Asset")]
        yield dataset_name, df[assets], pd.read_csv(rf_path)


# ── Entry points ─────────────────────────────────────────────────────────────
# Settings default to RunSettings() = config.py (the FYP values), the
# algorithms to config.RUN_ALGORITHMS (None = all); output to
# config.RESULTS_DIR unless another run folder is given.


def main_simulated(
    output_dir: Path | str = RESULTS_DIR,
    *,
    settings: RunSettings | None = None,
    algorithms: Sequence[str] | None = RUN_ALGORITHMS,
    resume: bool = False,
) -> list[Path]:
    """Run on the saved CSVs of every DGP (simulated_datasets.DGPS)."""
    sim_files = []
    for label in DGPS:
        data_csv, rf_csv = sim_paths(label)
        sim_files.append((label, data_csv.name, rf_csv.name))

    return call_all_simulated_datasets(
        SIM_DATA_DIR,
        sim_files,
        output_dir=output_dir,
        settings=settings,
        algorithms=algorithms,
        resume=resume,
    )


def main(
    output_dir: Path | str = RESULTS_DIR,
    *,
    settings: RunSettings | None = None,
    algorithms: Sequence[str] | None = RUN_ALGORITHMS,
    resume: bool = False,
) -> list[Path]:
    """Run on the Kenneth French files in config.FRENCH_PORTFOLIO_FILES, in
    the date window config.START_DATE … config.END_DATE."""
    return call_all_datasets(
        [DATASETS_DIR / f for f in FRENCH_PORTFOLIO_FILES],
        risk_free_path=RF_PATH,
        output_dir=output_dir,
        settings=settings,
        algorithms=algorithms,
        resume=resume,
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Run the algorithms on every dataset (settings: config.py)."
    )
    parser.add_argument(
        "--simulated",
        action="store_true",
        help="run on the simulated datasets instead of the Kenneth French files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR,
        help=f"run folder (default {RESULTS_DIR.name}/); relative to dev/. "
        "Existing dataset folders are never overwritten",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=list(ALGORITHMS),
        metavar="NAME",
        help="only these algorithms (default: config.RUN_ALGORITHMS, None = "
        f"all): {', '.join(ALGORITHMS)}",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue a stopped run in --out (same settings): datasets and "
        "algorithms already done are skipped, the rest runs",
    )
    parser.add_argument(
        "--necessity",
        action="store_true",
        help="possibilistic: also run the necessity schemes (slow)",
    )
    parser.add_argument(
        "--merge-threshold",
        type=float,
        default=MERGE_THRESHOLD,
        metavar="H",
        help="possibilistic: merge models whose Hellinger distance is below "
        "H (default: no merging; the FYP used 0.15)",
    )
    args = parser.parse_args()
    run = main_simulated if args.simulated else main
    run(
        ROOT / args.out,  # an absolute --out stays as it is
        settings=RunSettings(
            necessity=args.necessity or USE_NECESSITY,
            merge_threshold=args.merge_threshold,
        ),
        algorithms=args.algorithms or RUN_ALGORITHMS,
        resume=args.resume,
    )


if __name__ == "__main__":
    _cli()
