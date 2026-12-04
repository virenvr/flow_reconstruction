"""Per-run logging: console (INFO) + ``logs/<run_id>/run.log`` (DEBUG) and a growing ``metrics.csv``."""
from __future__ import annotations

import csv
import functools
import logging
import sys
from pathlib import Path
from typing import Any, Callable

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(module)s | %(message)s"


def setup_logger(run_id: str, log_dir: Path) -> logging.Logger:
    """Logger named after the run; also attached as the root project logger ``capstone``."""
    logger = logging.getLogger("capstone")
    logger.setLevel(logging.DEBUG)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    fmt = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)

    log_dir.mkdir(parents=True, exist_ok=True)
    fileh = logging.FileHandler(log_dir / "run.log", mode="a")
    fileh.setLevel(logging.DEBUG)
    fileh.setFormatter(fmt)
    logger.addHandler(fileh)
    logger.propagate = False
    logger.debug("Logger ready for run %s", run_id)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("capstone")


class MetricsLogger:
    """Append rows of metrics to ``metrics.csv``; the header grows when new keys appear."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows: list[dict[str, Any]] = []
        self.fields: list[str] = []

    def log(self, row: dict[str, Any]) -> None:
        self.rows.append(dict(row))
        new = [k for k in row if k not in self.fields]
        if new:
            self.fields.extend(new)
            self._rewrite()
        else:
            with open(self.path, "a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=self.fields).writerow(row)

    def _rewrite(self) -> None:
        with open(self.path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.fields)
            writer.writeheader()
            for r in self.rows:
                writer.writerow(r)


def log_exceptions(func: Callable) -> Callable:
    """Decorator for entry points: log any exception (with traceback) before exiting."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except SystemExit:
            raise
        except BaseException:
            get_logger().exception("Unhandled exception in %s", func.__module__)
            raise

    return wrapper
