"""Collapsing the negative tags box, the shown concept set, and the order of
expansion and the blacklist check."""

import pytest
from PySide6.QtCore import Qt

from teikr.config import config
from teikr.globals import PromptMode
from teikr.persistence.app_info_cache import app_info_cache
from teikr.presets.preset import Preset
from teikr.ui.app_window.sidebar_panel import SidebarPanel

KEY = SidebarPanel.NEGATIVE_TAGS_COLLAPSED_KEY


@pytest.fixture
def collapsed_window(qapp, request):
    """An AppWindow built after a previous session saved the box collapsed."""
    app_info_cache.set(KEY, True)
    return request.getfixturevalue("app_window")


class TestNegativeTagsCollapse:
    def test_expanded_when_nothing_is_saved(self, app_window):
        sp = app_window.sidebar_panel
        assert sp.negative_tags_toggle.isChecked()
        assert not sp.negative_tags_box.isHidden()
        assert sp.negative_tags_toggle.arrowType() == Qt.ArrowType.DownArrow

    def test_collapsing_hides_the_box_and_saves_the_setting(self, app_window):
        sp = app_window.sidebar_panel
        sp.negative_tags_toggle.click()
        assert sp.negative_tags_box.isHidden()
        assert sp.negative_tags_toggle.arrowType() == Qt.ArrowType.RightArrow
        assert app_info_cache.get(KEY) is True

    def test_expanding_again_shows_the_box_and_saves_the_setting(self, app_window):
        sp = app_window.sidebar_panel
        sp.negative_tags_toggle.click()
        sp.negative_tags_toggle.click()
        assert not sp.negative_tags_box.isHidden()
        assert app_info_cache.get(KEY) is False

    def test_a_saved_collapse_is_restored_at_startup(self, collapsed_window):
        sp = collapsed_window.sidebar_panel
        assert not sp.negative_tags_toggle.isChecked()
        assert sp.negative_tags_box.isHidden()
        assert sp.negative_tags_toggle.arrowType() == Qt.ArrowType.RightArrow

    def test_the_setting_is_not_part_of_the_run_config(self, app_window):
        before = app_window.runner_app_config.to_dict()
        app_window.sidebar_panel.negative_tags_toggle.click()
        after = app_window.runner_app_config.to_dict()
        assert before == after

    def test_collapsed_negative_tags_still_reach_the_config(self, app_window):
        sp = app_window.sidebar_panel
        sp.negative_tags_toggle.click()
        sp.negative_tags_box.setPlainText("blurry")
        sp.set_negative_tags()
        assert app_window.runner_app_config.negative_tags == "blurry"


@pytest.fixture
def konzepte(app_window, monkeypatch):
    """A second concept set in the sidebar's combo."""
    monkeypatch.setitem(config.concepts_dirs, "Konzepte", "/app/Konzepte")
    app_window.sidebar_panel.concepts_dir_combo.addItem("Konzepte")
    return app_window


class TestConceptsDirCombo:
    def test_shows_the_stored_set(self, konzepte):
        konzepte.runner_app_config.prompter_config.concepts_dir = "/app/Konzepte"
        konzepte.sidebar_panel.set_concepts_dir_from_config()
        assert konzepte.sidebar_panel.concepts_dir_combo.currentText() == "Konzepte"

    def test_a_config_from_history_updates_the_combo(self, konzepte):
        konzepte.runner_app_config.prompter_config.concepts_dir = "/app/Konzepte"
        konzepte._set_widgets_from_config()
        assert konzepte.sidebar_panel.concepts_dir_combo.currentText() == "Konzepte"

    def test_a_path_from_another_install_becomes_the_local_one(self, konzepte):
        prompter_config = konzepte.runner_app_config.prompter_config
        prompter_config.concepts_dir = "/other/machine/Konzepte"
        konzepte.sidebar_panel.set_concepts_dir_from_config()
        assert prompter_config.concepts_dir == "/app/Konzepte"

    def test_an_unconfigured_set_falls_back_to_the_default(self, konzepte):
        prompter_config = konzepte.runner_app_config.prompter_config
        prompter_config.concepts_dir = "/gone/Sammlung"
        konzepte.sidebar_panel.set_concepts_dir_from_config()
        assert konzepte.sidebar_panel.concepts_dir_combo.currentText() == config.default_concepts_dir
        assert prompter_config.concepts_dir == config.concepts_dirs[config.default_concepts_dir]


class TestPositiveTagExpansion:
    @pytest.fixture
    def validated(self, app_window, monkeypatch):
        seen = []
        monkeypatch.setitem(config.wildcards, "wild", "expanded text")

        def validate(text):
            seen.append(text)
            return True

        monkeypatch.setattr(app_window.run_ctrl, "validate_blacklist", validate)
        return seen

    def test_the_check_sees_what_a_variable_stands_for(self, app_window, validated):
        app_window.sidebar_panel.positive_tags_box.setPlainText("$wild")
        app_window.sidebar_panel.set_positive_tags()
        assert validated == ["expanded text"]
        assert app_window.sidebar_panel.positive_tags_box.toPlainText() == "expanded text"

    def test_a_failed_check_leaves_the_box_as_typed(self, app_window, validated, monkeypatch):
        monkeypatch.setattr(app_window.run_ctrl, "validate_blacklist", lambda text: False)
        app_window.sidebar_panel.positive_tags_box.setPlainText("$wild")
        app_window.sidebar_panel.set_positive_tags()
        assert app_window.sidebar_panel.positive_tags_box.toPlainText() == "$wild"

    def test_a_deferred_variable_stays_in_the_box(self, app_window, validated):
        app_window.sidebar_panel.positive_tags_box.setPlainText("$$wild")
        app_window.sidebar_panel.set_positive_tags()
        assert app_window.sidebar_panel.positive_tags_box.toPlainText() == "$$wild"


class TestPresetPromptMode:
    @pytest.fixture
    def combo(self, app_window, monkeypatch):
        """The mode selection, without the password check of some modes."""
        monkeypatch.setattr("teikr.ui.auth.password_utils.check_password_required", lambda *_args, **_kw: None)
        return app_window.sidebar_panel.prompt_mode_combo

    @pytest.mark.parametrize("mode", PromptMode.selectable())
    def test_applying_a_preset_selects_its_mode(self, app_window, combo, mode):
        combo.setCurrentText((PromptMode.SFW if mode is not PromptMode.SFW else PromptMode.FIXED).display())
        app_window.sidebar_panel.set_widgets_from_preset(Preset("p", mode, "a cat", ""))
        assert PromptMode.get(combo.currentText()) is mode

    def test_the_improve_mode_selects_fixed_and_switches_improving_on(self, app_window, combo):
        combo.setCurrentText(PromptMode.SFW.display())
        app_window.sidebar_panel.set_widgets_from_preset(Preset("p", PromptMode.IMPROVE, "a cat", ""))
        assert PromptMode.get(combo.currentText()) is PromptMode.FIXED
        assert app_window.sidebar_panel.improve_prompts_check.isChecked()

    def test_an_unknown_mode_keeps_the_selection_and_applies_the_rest(self, app_window, combo):
        combo.setCurrentText(PromptMode.SFW.display())
        app_window.sidebar_panel.set_widgets_from_preset(Preset("p", "nonsense", "a cat", ""))
        assert PromptMode.get(combo.currentText()) is PromptMode.SFW
        assert app_window.sidebar_panel.positive_tags_box.toPlainText() == "a cat"


class TestImprovePrompts:
    def test_switch_and_wish_reach_a_run_of_the_users(self, app_window):
        panel = app_window.sidebar_panel
        assert app_window.get_basic_run_config().improve_prompts is False
        panel.improve_prompts_check.setChecked(True)
        panel.improve_wish_entry.setText(" more mood ")
        args = app_window.get_basic_run_config()
        assert (args.improve_prompts, args.improve_wish) == (True, "more mood")

    def test_they_are_written_through_for_a_server_run(self, app_window):
        panel = app_window.sidebar_panel
        panel.improve_prompts_check.setChecked(True)
        panel.improve_wish_entry.setText("more mood")
        app_window.sync_config_from_widgets()
        config = app_window.runner_app_config
        assert (config.improve_prompts, config.improve_wish) == (True, "more mood")

    def test_they_are_restored_from_the_config(self, app_window):
        config = app_window.runner_app_config
        config.improve_prompts, config.improve_wish = True, "more mood"
        app_window._set_widgets_from_config()
        panel = app_window.sidebar_panel
        assert panel.improve_prompts_check.isChecked()
        assert panel.improve_wish_entry.text() == "more mood"

    def test_the_wish_shows_only_while_switched_on(self, app_window):
        panel = app_window.sidebar_panel
        assert panel.improve_wish_entry.isHidden()
        panel.improve_prompts_check.setChecked(True)
        assert not panel.improve_wish_entry.isHidden()

    def test_switching_it_on_without_an_llm_opens_the_settings(self, app_window, monkeypatch):
        opened = []
        monkeypatch.setattr(app_window.window_launcher, "open_llm_settings", lambda: opened.append(True))
        app_window.sidebar_panel.improve_prompts_check.click()
        assert opened == [True]
        app_window.sidebar_panel.improve_prompts_check.click()
        assert opened == [True]
