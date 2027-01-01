"""UI tests for PromptGeneratorWindow — on-demand prompt preview dialog."""
import threading
import time

import pytest
from PySide6.QtWidgets import QApplication

import teikr.ui.prompts.prompt_generator_window as window_module
from extensions.llm import LLMResponseException
from teikr.prompts.blacklist import Blacklist, BlacklistItem
from teikr.ui.prompts.prompt_generator_window import PromptGeneratorWindow
from lib.translations import _
from tests.utils import close_window


@pytest.fixture(autouse=True)
def one_item_blacklist(app_window):
    """Replace the shipped blacklist, which AppWindow loads, with a single item.

    Every test starts with an empty filter cache, so generating a prompt checks
    whole word lists, the dictionary included, against each item. One item
    keeps that filtering in the path at a fraction of the time.
    """
    Blacklist.set_blacklist([BlacklistItem("zzqx")])


class TestPromptGeneratorWindowOpens:
    def test_opens_and_shows_no_prompt_status(self, app_window):
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            assert win._status.text() != ""
        finally:
            win.close()

    def test_text_boxes_empty_before_generation(self, app_window):
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            assert win._positive_box.toPlainText() == ""
            assert win._negative_box.toPlainText() == ""
        finally:
            win.close()


class TestPromptGeneratorWindowGuards:
    """Actions that should show a toast rather than crash when nothing is generated yet."""

    def _capture_toasts(self, app_window):
        toasts = []
        app_window.app_actions._actions["toast"] = lambda msg, **kw: toasts.append(msg)
        return toasts

    def test_copy_positive_before_generate_shows_toast(self, app_window):
        toasts = self._capture_toasts(app_window)
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            win._copy_positive_btn.click()
            QApplication.processEvents()
            assert len(toasts) == 1
        finally:
            win.close()

    def test_copy_negative_before_generate_shows_toast(self, app_window):
        toasts = self._capture_toasts(app_window)
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            win._copy_negative_btn.click()
            QApplication.processEvents()
            assert len(toasts) == 1
        finally:
            win.close()

    def test_save_before_generate_shows_toast(self, app_window):
        toasts = self._capture_toasts(app_window)
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            win._save_history_btn.click()
            QApplication.processEvents()
            assert len(toasts) == 1
        finally:
            win.close()

    def test_generate_once_produces_nonempty_positive(self, app_window):
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            win._generate_btn.click()
            QApplication.processEvents()
            assert win._positive_box.toPlainText().strip() != ""
        finally:
            win.close()

    def test_generate_once_updates_status(self, app_window):
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            initial_status = win._status.text()
            win._generate_btn.click()
            QApplication.processEvents()
            assert win._status.text() != initial_status
        finally:
            win.close()

    def test_copy_positive_after_generate_shows_toast(self, app_window):
        toasts = self._capture_toasts(app_window)
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            win._generate_btn.click()
            QApplication.processEvents()
            toasts.clear()
            win._copy_positive_btn.click()
            QApplication.processEvents()
            assert toasts[0] == _("Copied to clipboard")
        finally:
            win.close()

    def test_save_after_generate_shows_toast(self, app_window):
        toasts = self._capture_toasts(app_window)
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            win._generate_btn.click()
            QApplication.processEvents()
            toasts.clear()
            win._save_history_btn.click()
            QApplication.processEvents()
            assert len(toasts) == 1
        finally:
            win.close()


class TestPromptGeneratorWindowSimilaritySets:
    def test_similarity_set_shown_as_written(self, app_window):
        from teikr.prompts.similarity_choices import PLACEHOLDER_PATTERN

        app_window.sidebar_panel.positive_tags_box.setPlainText("[[~woman,man]], portrait")
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        try:
            win._generate_btn.click()
            QApplication.processEvents()
            positive = win._positive_box.toPlainText()
            assert "[[~woman,man]]" in positive
            assert PLACEHOLDER_PATTERN.search(positive) is None
        finally:
            win.close()


class TestImproveWithLLM:
    @pytest.fixture
    def actions(self, app_window):
        """Records toasts and alerts."""
        shown = {"toast": [], "alert": []}
        app_window.app_actions._actions["toast"] = lambda msg, **kw: shown["toast"].append(msg)
        app_window.app_actions._actions["_alert"] = lambda title, msg, **kw: shown["alert"].append(msg)
        return shown

    @pytest.fixture
    def win(self, app_window, app_config, actions):
        app_config.llm_enabled = True
        win = PromptGeneratorWindow(parent=app_window, app_actions=app_window.app_actions)
        win._last_positive = "a cat"
        win._last_negative = "blurry"
        win._positive_box.setPlainText("a cat")
        yield win
        close_window(win)

    def improve(self, win, monkeypatch, outcome):
        """Click Improve and deliver *outcome*; returns what was asked for."""
        asked = []

        def fake_improve(**kwargs):
            asked.append(kwargs)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(window_module, "improve_prompt", fake_improve)
        win._improve_btn.click()
        deadline = time.monotonic() + 5
        while not win._improve_btn.isEnabled() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        assert win._improve_btn.isEnabled()
        return asked

    def test_a_suggestion_changes_nothing_until_applied(self, win, monkeypatch):
        win._wish_edit.setText("more mood")
        [asked] = self.improve(win, monkeypatch, "a tabby cat")
        assert (asked["prompt"], asked["wish"]) == ("a cat", "more mood")
        assert win._suggestion_panel.isVisibleTo(win)
        assert win._suggestion_box.toPlainText() == "a tabby cat"
        assert win._positive_box.toPlainText() == win._last_positive == "a cat"

        win._apply_btn.click()
        assert win._positive_box.toPlainText() == win._last_positive == "a tabby cat"
        assert win._last_negative == "blurry"
        assert not win._suggestion_panel.isVisibleTo(win)

    def test_a_discarded_suggestion_leaves_the_prompt(self, win, monkeypatch):
        self.improve(win, monkeypatch, "a tabby cat")
        win._discard_btn.click()
        assert win._last_positive == "a cat"
        assert not win._suggestion_panel.isVisibleTo(win)

    def test_an_error_reaches_the_user(self, win, monkeypatch, actions):
        self.improve(win, monkeypatch, LLMResponseException("boom"))
        assert actions["alert"] == ["boom"]
        assert not win._suggestion_panel.isVisibleTo(win)

    @pytest.mark.parametrize("abandon", ["stop", "reject", "close", "_generate_once"])
    def test_an_abandoned_request_is_cancelled_and_its_answer_dropped(self, win, monkeypatch, actions, abandon):
        release, started, returned = threading.Event(), threading.Event(), threading.Event()
        tokens = []

        def blocking_improve(cancel, **_kwargs):
            tokens.append(cancel)
            started.set()
            release.wait(5)
            returned.set()
            return "too late"

        monkeypatch.setattr(window_module, "improve_prompt", blocking_improve)
        suggestions = []
        monkeypatch.setattr(win, "_on_improved", suggestions.append)
        win._improve_btn.click()
        assert started.wait(5)
        getattr(win, abandon)()
        assert tokens[0].is_cancelled
        release.set()
        assert returned.wait(5)
        for _round in range(10):
            QApplication.processEvents()
            time.sleep(0.01)
        assert suggestions == []
        assert actions["alert"] == []

    def test_switched_off_it_leads_to_the_settings(self, win, app_window, app_config, monkeypatch):
        app_config.llm_enabled = False
        opened = []
        monkeypatch.setattr(app_window.window_launcher, "open_llm_settings", lambda: opened.append(True))
        win._improve_btn.click()
        assert opened == [True]
        assert win._improve_btn.isEnabled()

    def test_without_a_prompt_nothing_is_asked(self, win, actions):
        win._last_positive = ""
        win._improve_btn.click()
        assert len(actions["toast"]) == 1
        assert win._improve_btn.isEnabled()
