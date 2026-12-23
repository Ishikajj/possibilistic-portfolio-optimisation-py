"""The record a pipeline run keeps in its run folder.

config.json — RunRecord: the settings (one run folder = one set of settings)
    and one entry per call: time, code version, datasets, algorithms; which
    datasets finished, which algorithms failed, which are done (what a
    resumed run skips); end time and duration. A call without an end time
    didn't finish.
run.log     — run_log: everything the package logs, and all warnings, with
    timestamps (appended).
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from possibilistic_portfolio.config import ROOT, SCALING_FACTOR

log = logging.getLogger(__name__)


class RunRecord:
    """One call of the pipeline, recorded in ``<folder>/config.json``.

    Raises if the folder already holds a run with other ``settings``, instead
    of mixing results. ``call`` = the call's own details (datasets, date
    window, algorithms). ``SCALING_FACTOR`` is what the evaluation will use.

    ``done``: with ``resume``, dataset -> algorithms whose outputs are saved,
    over every earlier call in the folder; None without.
    """

    def __init__(
        self,
        folder: Path,
        settings: dict[str, Any],
        *,
        resume: bool = False,
        **call: Any,
    ) -> None:
        self.path = folder / "config.json"
        self.failures: dict[str, dict[str, str]] = {}
        # through JSON, so it compares equal to what config.json holds
        # (tuples come back as lists)
        settings = json.loads(json.dumps(settings, default=str))
        config: dict[str, Any] = {
            "SCALING_FACTOR": SCALING_FACTOR,
            "settings": settings,
            "calls": [],
        }
        if self.path.exists():
            config = json.loads(self.path.read_text())
            if config.get("settings") != settings:
                raise ValueError(
                    f"{self.path} was written by a run with other settings; "
                    "use a new output folder (one run folder = one set of "
                    "settings)"
                )
        self.done: dict[str, set[str]] | None = None
        if resume:
            self.done = {}
            for earlier in config["calls"]:
                for dataset, names in earlier.get("done", {}).items():
                    self.done.setdefault(dataset, set()).update(names)
        config["calls"].append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "code": _code_version(),
                **call,
                "finished": [],
                "failed": {},
                "done": {},
            }
        )
        folder.mkdir(parents=True, exist_ok=True)
        self._write(config)

    def algorithm_done(self, dataset: str, name: str) -> None:
        """All outputs of one algorithm are saved."""
        with self._call() as call:
            call["done"].setdefault(dataset, []).append(name)

    def dataset_done(self, dataset: str, failed: dict[str, str]) -> None:
        """Every algorithm ran on a dataset: "finished", or "failed" with
        the ones that failed (algorithm -> error)."""
        with self._call() as call:
            if failed:
                self.failures[dataset] = call["failed"][dataset] = failed
            else:
                call["finished"].append(dataset)

    def end(self) -> None:
        """Record the end time and duration, and log the failures."""
        with self._call() as call:
            now = datetime.now()
            started = datetime.fromisoformat(call["time"])
            call["end_time"] = now.isoformat(timespec="seconds")
            call["duration_min"] = round(
                (now - started).total_seconds() / 60, 1
            )
        if not self.failures:
            log.info("Run finished: every algorithm ran on every dataset")
            return
        n = sum(len(errors) for errors in self.failures.values())
        log.error("Run finished with %d failed algorithm run(s):", n)
        for dataset, errors in self.failures.items():
            for name, err in errors.items():
                log.error("  %s / %s: %s", dataset, name, err)

    @contextmanager
    def _call(self) -> Generator[dict[str, Any]]:
        """This call's entry (the last one) in config.json, to change; saved
        when the block ends."""
        config = json.loads(self.path.read_text())
        yield config["calls"][-1]
        self._write(config)

    def _write(self, config: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(config, indent=2, default=str) + "\n")


def _code_version() -> str | None:
    """Short git commit of the code, "+ uncommitted changes" if the working
    tree differs from it; None when git isn't available."""
    try:
        commit, status = (
            subprocess.run(
                ["git", *args],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            for args in (
                ["rev-parse", "--short", "HEAD"],
                ["status", "--porcelain", "--untracked-files=no"],
            )
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit} + uncommitted changes" if status else commit


@contextmanager
def run_log(output_dir: Path) -> Generator[None]:
    """Log the package (every ``possibilistic_portfolio`` module) and all
    warnings, with timestamps, to the terminal and to
    ``<output_dir>/run.log`` (appended) while the block runs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        logging.FileHandler(output_dir / "run.log"),
    ]
    loggers = [
        logging.getLogger("possibilistic_portfolio"),
        logging.getLogger("py.warnings"),  # warnings.warn, via captureWarnings
    ]
    for handler in handlers:
        handler.setFormatter(formatter)
    for logger in loggers:
        logger.setLevel(logging.INFO)
        for handler in handlers:
            logger.addHandler(handler)
    logging.captureWarnings(True)
    try:
        yield
    finally:
        logging.captureWarnings(False)
        for logger in loggers:
            for handler in handlers:
                logger.removeHandler(handler)
        for handler in handlers:
            handler.close()


def duration(seconds: float) -> str:
    """For the log: "3 min 12 s", or "4.2 s" under a minute."""
    minutes, secs = divmod(round(seconds), 60)
    return f"{minutes} min {secs} s" if minutes else f"{seconds:.1f} s"
