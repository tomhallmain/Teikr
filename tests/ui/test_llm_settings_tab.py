"""The Config window's LLM tab and its part in saving. No server is contacted."""

import time

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

import teikr.ui.llm.llm_settings_tab as tab_module
from extensions.llm import HealthStatus
from lib.translations import _
from teikr.config import Config
from teikr.llm.api_key import get_api_key, set_api_key
from teikr.ui.config_window import ConfigWindow
from teikr.ui.llm.llm_settings_tab import LLMSettingsTab, server_lists_model
from tests.utils import close_window

REMOTE_URL = "https://llm.example/v1"
REMOTE_SERVER = f"openai_compatible {REMOTE_URL}"


@pytest.fixture(autouse=True)
def messages(monkeypatch):
    """Records the message boxes; a question is answered with yes."""
    shown = {"warning": [], "critical": [], "question": [], "information": []}
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args, kind=kind: shown[kind].append(args[2]))

    def question(*args):
        shown["question"].append(args[2])
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    return shown


@pytest.fixture
def make_window(qapp):
    windows = []

    def make():
        windows.append(ConfigWindow())
        return windows[-1]

    yield make
    for window in windows:
        close_window(window)


@pytest.fixture
def window(make_window):
    return make_window()


@pytest.fixture
def tab(window):
    return window._llm_tab


@pytest.fixture
def make_tab(qapp):
    return LLMSettingsTab


def choose_remote(tab, model="some-model"):
    tab.backend_combo.setCurrentIndex(tab.backend_combo.findData("openai_compatible"))
    tab.base_url_edit.setText(REMOTE_URL)
    tab.model_combo.setEditText(model)


def result_for(tab, health, models=None, error=""):
    return {"settings": tab._entered_settings(), "health": health, "models": models, "error": error}


def test_the_tab_is_where_the_launcher_selects_it(window):
    window.select_tab(ConfigWindow.LLM_TAB)
    assert window._tabs.currentWidget() is window._llm_tab


class TestSaving:
    def test_both_tabs_are_saved_together(self, window, tab, messages):
        window._le_comfyui_url.setText("http://127.0.0.1:2")
        choose_remote(tab)
        tab.enabled_check.setChecked(True)
        tab.image_model_combo.setEditText("eyes")
        tab.api_key_edit.setText("secret")
        window._save_config()

        saved = Config()
        assert saved.comfyui_url == "http://127.0.0.1:2"
        assert saved.llm_enabled is True
        assert (saved.llm_backend, saved.llm_base_url) == ("openai_compatible", REMOTE_URL)
        assert (saved.llm_model_name, saved.llm_image_model) == ("some-model", "eyes")
        with open(saved.config_path, encoding="utf-8") as f:
            assert "secret" not in f.read()
        assert get_api_key(REMOTE_SERVER) == "secret"
        assert len(messages["information"]) == 1
        assert tab.api_key_edit.text() == ""
        assert not tab.is_modified()

    def test_an_unusable_llm_value_does_not_block_the_other_settings(self, make_window, app_config, messages):
        app_config.llm_thinking_model = "nonsense"
        window = make_window()
        window._le_comfyui_url.setText("http://127.0.0.1:2")
        window._save_config()
        assert messages["warning"] == []
        assert Config().comfyui_url == "http://127.0.0.1:2"

    def test_an_unusable_value_shown_on_the_tab_is_corrected(self, make_window, app_config):
        app_config.llm_timeout_seconds = "soon"
        window = make_window()
        window._save_config()
        assert Config().llm_timeout_seconds == Config.LLM_DEFAULTS["llm_timeout_seconds"]
        assert app_config.llm_timeout_seconds == Config.LLM_DEFAULTS["llm_timeout_seconds"]

    def test_a_problem_on_the_tab_saves_nothing_and_shows_it(self, window, tab, messages):
        window._le_comfyui_url.setText("http://127.0.0.1:2")
        choose_remote(tab, model="")
        window._save_config()
        assert len(messages["warning"]) == 1
        assert window._tabs.currentWidget() is tab
        assert Config().comfyui_url != "http://127.0.0.1:2"

    def test_changing_the_server_deletes_the_old_key(self, window, tab):
        assert set_api_key(REMOTE_SERVER, "secret")
        tab.base_url_edit.setText("http://127.0.0.1:2")
        window._save_config()
        assert get_api_key(REMOTE_SERVER) == ""

    @pytest.mark.parametrize("remove, expected", [(False, "secret"), (True, "")])
    def test_a_blank_key_field_keeps_the_key_unless_removal_is_checked(self, make_window, remove, expected):
        assert set_api_key(REMOTE_SERVER, "secret")
        window = make_window()
        choose_remote(window._llm_tab)
        window._llm_tab.remove_key_check.setChecked(remove)
        window._save_config()
        assert get_api_key(REMOTE_SERVER) == expected

    def test_an_unreadable_key_is_not_deleted_unasked(self, window, tab, monkeypatch):
        changes = []
        monkeypatch.setattr(tab_module, "stored_key_problem", lambda: "unreadable")
        monkeypatch.setattr(tab_module, "set_api_key", lambda *args: changes.append(args) or True)
        tab.model_combo.setEditText("other")
        window._save_config()
        assert Config().llm_model_name == "other"
        assert changes == []

    def test_a_key_that_cannot_be_stored_is_reported(self, window, tab, messages, monkeypatch):
        monkeypatch.setattr(tab_module, "set_api_key", lambda *_args: False)
        tab.api_key_edit.setText("secret")
        window._save_config()
        assert len(messages["warning"]) == 1
        assert messages["information"] == []
        assert tab.api_key_edit.text() == "secret"


class TestRemoteServers:
    def test_a_new_one_is_confirmed_once(self, window, tab, messages):
        choose_remote(tab)
        window._save_config()
        tab.timeout_spin.setValue(200)
        window._save_config()
        assert Config().llm_timeout_seconds == 200
        assert len(messages["question"]) == 1
        assert REMOTE_URL in messages["question"][0]

    def test_declining_saves_nothing(self, window, tab, messages, monkeypatch):
        monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.No)
        choose_remote(tab)
        tab.api_key_edit.setText("secret")
        window._save_config()
        assert messages["information"] == []
        assert Config().llm_backend == "ollama"
        assert get_api_key(REMOTE_SERVER) == ""

    def test_a_local_one_is_not_questioned(self, window, tab, messages):
        tab.base_url_edit.setText("http://127.0.0.1:2")
        window._save_config()
        assert messages["question"] == []


class TestFields:
    def test_they_follow_the_server(self, tab):
        assert tab.context_spin.isEnabled()
        assert not tab.daily_limit_spin.isEnabled()
        assert tab.remote_label.isHidden()
        choose_remote(tab)
        assert not tab.context_spin.isEnabled()
        assert tab.daily_limit_spin.isEnabled()
        assert not tab.remote_label.isHidden()

    def test_the_tab_opens_despite_invalid_values(self, make_tab, app_config):
        app_config.llm_enabled = "yes"
        app_config.llm_backend = 5
        app_config.llm_base_url = 5
        app_config.llm_timeout_seconds = "soon"
        app_config.llm_thinking_model = "nonsense"
        tab = make_tab()
        assert not tab.enabled_check.isChecked()
        assert tab.timeout_spin.value() == Config.LLM_DEFAULTS["llm_timeout_seconds"]
        tab._on_test_clicked()
        assert tab.status_label.text()
        assert tab.test_btn.isEnabled()


class TestConnectionTest:
    def test_it_offers_the_models_and_keeps_the_entered_ones(self, tab):
        tab.model_combo.setEditText("mine")
        tab.image_model_combo.setEditText("b")
        tab._on_test_finished(result_for(tab, HealthStatus(True, True), models=["a", "b"]))
        for combo, entered in ((tab.model_combo, "mine"), (tab.image_model_combo, "b")):
            assert [combo.itemText(i) for i in range(combo.count())] == ["a", "b"]
            assert combo.currentText() == entered
        text = tab.status_label.text()
        assert _("The model \"{0}\" is not among them.").format("mine") in text
        assert _("The model \"{0}\" is not among them.").format("b") not in text

    def test_it_reports_an_unreachable_server(self, tab):
        tab._on_test_finished(result_for(tab, HealthStatus(False, False, "refused")))
        assert tab.status_label.text() == _("Not reachable: {0}").format("refused")

    def test_it_runs_on_a_thread_with_the_entered_key(self, tab, monkeypatch):
        tested = []

        def fake_check(settings):
            tested.append(settings)
            return {"settings": settings, "health": HealthStatus(True, True), "models": ["a"], "error": ""}

        monkeypatch.setattr(tab_module, "check_server", fake_check)
        choose_remote(tab)
        tab.api_key_edit.setText("secret")
        tab._on_test_clicked()
        assert not tab.test_btn.isEnabled()
        deadline = time.monotonic() + 5
        while not tab.test_btn.isEnabled() and time.monotonic() < deadline:
            QApplication.processEvents()
            time.sleep(0.01)
        assert tab.test_btn.isEnabled()
        assert (tested[0].resolved_base_url, tested[0].api_key) == (REMOTE_URL, "secret")

    def test_a_stored_key_is_not_sent_to_another_server(self, tab, monkeypatch):
        assert set_api_key(REMOTE_SERVER, "secret")
        started = []

        class FakeThread:
            def __init__(self, target, **_kwargs):
                self._target = target

            def start(self):
                self._target()

        monkeypatch.setattr(tab_module.threading, "Thread", FakeThread)
        monkeypatch.setattr(
            tab_module, "check_server",
            lambda settings: started.append(settings) or result_for(tab, HealthStatus(True, True), models=[]))
        choose_remote(tab)
        tab.base_url_edit.setText("https://other.example/v1")
        tab._on_test_clicked()
        assert started[0].api_key == ""

    def test_a_model_matches_with_and_without_the_latest_tag(self):
        assert server_lists_model(["mistral:latest"], "mistral")
        assert server_lists_model(["mistral"], "mistral")
        assert not server_lists_model(["mistral:7b"], "mistral")
