"""How the last runs ended, for clients that ask by run id.

A run is over when its loop has ended and the generations it dispatched, which
go on on pool threads, are done as well. One whose generations all failed
counts as failed. Kept in memory only, for the last ``MAX_RUNS`` runs.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

MAX_RUNS = 1000

RUNNING = "running"
FINISHED = "finished"
CANCELLED = "cancelled"
FAILED = "failed"
#: Accepted and staged, then refused when its turn came.
REJECTED = "rejected"


@dataclass
class _Run:
    ended_as: str = ""
    reason: str = ""
    in_flight: int = 0
    succeeded: int = 0
    failed: int = 0
    last_error: str = ""


class RunOutcomes:
    """Every method takes the run's id and ignores an empty one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, _Run] = OrderedDict()

    def _run(self, run_id: str) -> _Run:
        """Called with _lock held."""
        run = self._runs.get(run_id)
        if run is None:
            run = self._runs[run_id] = _Run()
            while len(self._runs) > MAX_RUNS:
                self._runs.popitem(last=False)
        return run

    def generation_started(self, run_id: str) -> None:
        if run_id:
            with self._lock:
                self._run(run_id).in_flight += 1

    def generation_ended(self, run_id: str, error: Optional[BaseException] = None) -> None:
        if not run_id:
            return
        with self._lock:
            run = self._run(run_id)
            run.in_flight = max(0, run.in_flight - 1)
            if error is None:
                run.succeeded += 1
            else:
                run.failed += 1
                run.last_error = str(error) or type(error).__name__

    def generation_not_started(self, run_id: str) -> None:
        """Takes back a ``generation_started`` whose task was never submitted."""
        if run_id:
            with self._lock:
                run = self._run(run_id)
                run.in_flight = max(0, run.in_flight - 1)

    def record_error(self, run_id: str, error: BaseException) -> None:
        """An error the run goes on after, outside of a generation."""
        if run_id:
            with self._lock:
                self._run(run_id).last_error = str(error) or type(error).__name__

    def run_ended(self, run_id: str, state: str, reason: Optional[str] = None) -> None:
        if run_id:
            with self._lock:
                run = self._run(run_id)
                run.ended_as, run.reason = state, reason or ""

    def describe(self, run_id: str) -> Optional[dict]:
        """``run_state`` with counts and a reason, None for a run that has not
        ended or is not known."""
        with self._lock:
            run = self._runs.get(run_id)
            if run is None or not run.ended_as:
                return None
            state, reason = run.ended_as, run.reason
            if state == FINISHED:
                if run.in_flight:
                    state = RUNNING
                else:
                    reason = run.last_error
                    if reason and not run.succeeded:
                        state = FAILED
            described = {"run_state": state}
            if state != REJECTED:
                described.update(generations_succeeded=run.succeeded, generations_failed=run.failed)
            if reason:
                described["reason"] = reason
            return described

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()


run_outcomes = RunOutcomes()
