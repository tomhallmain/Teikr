"""The Config window's tab for the cloud backends' API keys."""

import pytest
from PySide6.QtWidgets import QMessageBox

import teikr.ui.cloud_keys_tab as tab_module
from teikr.generators.cloud_api_key import get_cloud_api_key, set_cloud_api_key
from teikr.ui.config_window import ConfigWindow
from tests.utils import close_window


@pytest.fixture(autouse=True)
def messages(monkeypatch):
    shown = {"warning": [], "information": []}
    for kind in shown:
        monkeypatch.setattr(QMessageBox, kind, lambda *args, kind=kind: shown[kind].append(args[2]))
    return shown


@pytest.fixture
def window(qapp):
    window = ConfigWindow()
    yield window
    close_window(window)


@pytest.fixture
def tab(window):
    """The tab as the user sees it once selected."""
    window.select_tab(ConfigWindow.CLOUD_KEYS_TAB)
    assert window._tabs.currentWidget() is window._cloud_keys_tab
    return window._cloud_keys_tab


def test_a_key_is_saved_with_the_window(window, tab, messages):
    assert not tab.remove_checks["bfl"].isEnabled()
    tab.key_edits["bfl"].setText("secret")
    window._save_config()
    assert get_cloud_api_key("bfl") == "secret"
    assert tab.key_edits["bfl"].text() == ""
    assert tab.remove_checks["bfl"].isEnabled()
    assert len(messages["information"]) == 1


def test_a_stored_key_is_kept_unless_its_deletion_is_checked(window, tab):
    for backend in ("bfl", "fal"):
        assert set_cloud_api_key(backend, "secret")
    tab.refresh()
    assert "secret" not in tab.key_edits["bfl"].placeholderText()
    tab.remove_checks["fal"].setChecked(True)
    window._save_config()
    assert get_cloud_api_key("bfl") == "secret"
    assert get_cloud_api_key("fal") == ""
    assert not tab.remove_checks["fal"].isChecked()


def test_a_key_that_cannot_be_stored_is_reported_and_stays(window, tab, messages, monkeypatch):
    monkeypatch.setattr(tab_module, "set_cloud_api_key", lambda *_args: False)
    tab.key_edits["bfl"].setText("secret")
    window._save_config()
    assert len(messages["warning"]) == 1
    assert messages["information"] == []
    assert tab.key_edits["bfl"].text() == "secret"
