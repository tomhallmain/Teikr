"""Runs an LLM request for a window on a thread of its own."""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, Signal

from extensions.llm import CancelToken, LLMGenerationCancelled, LLMResponseException
from lib.logging_setup import get_logger
from lib.translations import _

logger = get_logger("ui.llm_worker")


class LLMWorker(QObject):
    """One request at a time. A connection can block until the first token, so
    stop() does not wait for the thread; its late result is dropped."""

    _finished = Signal(int, object)

    def __init__(self, parent: QObject):
        super().__init__(parent)
        # Each request gets a number, by which an abandoned one is recognized.
        self._request = 0
        self._cancel: Optional[CancelToken] = None
        self._on_finished: Optional[Callable[[Any], None]] = None
        self._finished.connect(self._deliver)

    @property
    def running(self) -> bool:
        return self._cancel is not None

    def start(self, work: Callable[[CancelToken], Any], on_finished: Callable[[Any], None]) -> None:
        """Call *work* on a thread, where it must not touch widgets, and
        *on_finished* on this object's thread with the result or the exception."""
        self.stop()
        self._cancel = CancelToken()
        self._on_finished = on_finished
        threading.Thread(
            target=self._run, args=(self._request, work, self._cancel), name="llm-request", daemon=True,
        ).start()

    def stop(self) -> bool:
        """Abandon the running request. False if there is none."""
        if self._cancel is None:
            return False
        self._cancel.cancel()
        self._cancel = None
        self._on_finished = None
        self._request += 1
        return True

    def _run(self, request: int, work: Callable[[CancelToken], Any], cancel: CancelToken) -> None:
        try:
            outcome = work(cancel)
        except (LLMGenerationCancelled, LLMResponseException) as e:
            outcome = e
        except Exception as e:
            logger.exception(_("LLM request failed: {0}").format(e))
            outcome = e
        try:
            self._finished.emit(request, outcome)
        except RuntimeError:
            pass  # The window was deleted while the request ran.

    def _deliver(self, request: int, outcome: Any) -> None:
        if request != self._request or self._on_finished is None:
            return
        on_finished = self._on_finished
        self._cancel = None
        self._on_finished = None
        self._request += 1
        on_finished(outcome)
