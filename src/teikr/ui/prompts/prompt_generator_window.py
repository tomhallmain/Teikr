"""
PromptGeneratorWindow -- generate one prompt on demand (PySide6 only).

This window intentionally does *not* run image generation. It only:
- generates a single prompt pair (positive/negative) per click
- displays the latest generated prompt
- allows copying prompts to clipboard
- optionally has the LLM suggest an improved version, used only once applied
- optionally stores the generated prompt in prompt history on demand
"""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lib.logging_setup import get_logger
from lib.multi_display_qt import SmartDialog
from teikr.llm.settings import llm_enabled
from teikr.models.model import Model
from teikr.prompts.prompt_improver import improve_prompt
from teikr.prompts.prompter import Prompter
from teikr.prompts.similarity_choices import restore_similarity_sets
from teikr.runs.run_config import RunConfig
from teikr.ui.app_style import AppStyle
from teikr.ui.llm.llm_worker import LLMWorker
from teikr.ui.prompts.prompt_config_window import PromptConfigWindow
from teikr.persistence.app_info_cache import app_info_cache
from teikr.globals import Globals, PromptMode
from lib.translations import _

if TYPE_CHECKING:
    from teikr.ui.app_actions import AppActions
    from teikr.ui.app_window.app_window import AppWindow

logger = get_logger("ui.prompt_generator_window")


class PromptGeneratorWindow(SmartDialog):
    """Generate prompts without starting any image generation run."""

    _instance = None

    def __init__(
        self,
        parent: AppWindow,
        app_actions: AppActions,
        geometry: str = "980x640",
    ):
        super().__init__(
            parent=parent,
            title=_("Prompt Generator"),
            geometry=geometry,
        )
        self.setStyleSheet(AppStyle.get_stylesheet())
        PromptGeneratorWindow._instance = self
        self._app = parent
        self._app_actions = app_actions
        self._last_positive = ""
        self._last_negative = ""
        # What the blacklist check of an improved version needs to know about
        # the last prompt.
        self._last_prompt_mode = PromptMode.SFW
        self._last_user_tags: frozenset[str] = frozenset()
        self._llm_worker = LLMWorker(self)

        self._build_ui()
        self._update_improve_buttons()
        self.show()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        info = QLabel(
            _(
                "Generate one prompt at a time using current UI settings. "
                "This does not run image generation and does not modify prompt history "
                "unless you click \"Save to Prompt History\"."
            )
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        btn_row = QHBoxLayout()
        self._generate_btn = QPushButton(_("Generate One Prompt"))
        self._generate_btn.clicked.connect(self._generate_once)
        btn_row.addWidget(self._generate_btn)

        self._copy_positive_btn = QPushButton(_("Copy Positive"))
        self._copy_positive_btn.clicked.connect(lambda: self._copy_text(self._positive_box.toPlainText()))
        btn_row.addWidget(self._copy_positive_btn)

        self._copy_negative_btn = QPushButton(_("Copy Negative"))
        self._copy_negative_btn.clicked.connect(lambda: self._copy_text(self._negative_box.toPlainText()))
        btn_row.addWidget(self._copy_negative_btn)

        self._save_history_btn = QPushButton(_("Save to Prompt History"))
        self._save_history_btn.clicked.connect(self._save_to_prompt_history)
        btn_row.addWidget(self._save_history_btn)

        btn_row.addStretch()
        self._llm_settings_btn = QPushButton(_("LLM Settings"))
        self._llm_settings_btn.clicked.connect(self._open_llm_settings)
        btn_row.addWidget(self._llm_settings_btn)
        layout.addLayout(btn_row)

        improve_row = QHBoxLayout()
        self._improve_btn = QPushButton(_("Improve with LLM"))
        self._improve_btn.setToolTip(
            _("Suggest a better positive prompt. Nothing changes until you apply the suggestion.")
        )
        self._improve_btn.clicked.connect(self._improve)
        improve_row.addWidget(self._improve_btn)
        self._wish_edit = QLineEdit()
        self._wish_edit.setPlaceholderText(_("What to change (optional), e.g. more mood, fewer details"))
        improve_row.addWidget(self._wish_edit, stretch=1)
        self._stop_btn = QPushButton(_("Stop"))
        self._stop_btn.clicked.connect(self.stop)
        improve_row.addWidget(self._stop_btn)
        layout.addLayout(improve_row)

        positive_row = QHBoxLayout()
        original_col = QVBoxLayout()
        original_col.addWidget(QLabel(_("Generated Positive Prompt")))
        self._positive_box = QPlainTextEdit()
        self._positive_box.setReadOnly(True)
        original_col.addWidget(self._positive_box)
        positive_row.addLayout(original_col, 1)

        self._suggestion_panel = QWidget()
        suggestion_col = QVBoxLayout(self._suggestion_panel)
        suggestion_col.setContentsMargins(0, 0, 0, 0)
        suggestion_col.addWidget(QLabel(_("Suggestion")))
        self._suggestion_box = QPlainTextEdit()
        self._suggestion_box.setReadOnly(True)
        suggestion_col.addWidget(self._suggestion_box)
        suggestion_btns = QHBoxLayout()
        self._apply_btn = QPushButton(_("Apply Suggestion"))
        self._apply_btn.clicked.connect(self._apply_suggestion)
        suggestion_btns.addWidget(self._apply_btn)
        self._discard_btn = QPushButton(_("Discard"))
        self._discard_btn.clicked.connect(self._discard_suggestion)
        suggestion_btns.addWidget(self._discard_btn)
        suggestion_btns.addStretch()
        suggestion_col.addLayout(suggestion_btns)
        self._suggestion_panel.setVisible(False)
        positive_row.addWidget(self._suggestion_panel, 1)
        layout.addLayout(positive_row)

        layout.addWidget(QLabel(_("Generated Negative Prompt")))
        self._negative_box = QPlainTextEdit()
        self._negative_box.setReadOnly(True)
        layout.addWidget(self._negative_box)

        self._status = QLabel(_("No prompt generated yet."))
        layout.addWidget(self._status)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _open_llm_settings(self) -> None:
        self._app.window_launcher.open_llm_settings()

    def _generate_once(self) -> None:
        self.stop()
        try:
            sp = self._app.sidebar_panel
            cfg = self._app.runner_app_config

            # Sync the latest prompt-config window values (if open) into cfg.
            PromptConfigWindow.set_args_from_prompter_config(RunConfig())

            prompt_mode = PromptMode.get(sp.prompt_mode_combo.currentText())
            cfg.prompter_config.prompt_mode = prompt_mode
            cfg.prompter_config.sparse_mixed_tags = cfg.sparse_mixed_tags

            positive_seed = sp.positive_tags_box.toPlainText().strip()
            negative_seed = sp.negative_tags_box.toPlainText().strip()
            positive_seed = positive_seed if positive_seed else str(Globals.DEFAULT_POSITIVE_PROMPT)
            base_negative = "" if Globals.OVERRIDE_BASE_NEGATIVE else str(Globals.DEFAULT_NEGATIVE_PROMPT)
            negative_seed = negative_seed if negative_seed else base_negative

            prev_positive_tags = Prompter.POSITIVE_TAGS
            prev_negative_tags = Prompter.NEGATIVE_TAGS
            prev_tags_apply_to_start = Prompter.TAGS_APPLY_TO_START
            try:
                Prompter.set_positive_tags(positive_seed)
                Prompter.set_negative_tags(negative_seed)
                Prompter.set_tags_apply_to_start(cfg.tags_apply_to_start)

                prompter = Prompter(
                    prompter_config=cfg.get_prompter_config_copy(),
                    get_specific_locations=Globals.PROMPTER_GET_SPECIFIC_LOCATIONS,
                    get_specific_times=Globals.PROMPTER_GET_SPECIFIC_TIMES,
                )
                positive, negative = prompter.generate_prompt(positive_seed, negative_seed)
                # [[~...]] sets are chosen per generation against its reference
                # image, so the preview shows them as written.
                positive = restore_similarity_sets(positive, prompter.last_similarity_choices)
                negative = restore_similarity_sets(negative, prompter.last_similarity_choices)
            finally:
                # Keep this preview flow side-effect free for the rest of the app.
                Prompter.set_positive_tags(prev_positive_tags)
                Prompter.set_negative_tags(prev_negative_tags)
                Prompter.set_tags_apply_to_start(prev_tags_apply_to_start)

            self._last_positive = positive
            self._last_negative = negative
            self._last_prompt_mode = prompt_mode
            self._last_user_tags = prompter.last_user_tags
            self._set_suggestion("")
            self._positive_box.setPlainText(positive)
            self._negative_box.setPlainText(negative)
            self._status.setText(_("Generated a new prompt."))
        except Exception as e:
            self._app_actions.alert(_("Prompt Generation Error"), str(e), kind="error", master=self)

    # ------------------------------------------------------------------
    # Improving with the LLM
    # ------------------------------------------------------------------
    def _improve(self) -> None:
        if self._llm_worker.running:
            return
        if not self._last_positive.strip():
            self._app_actions.toast(_("Generate a prompt first."))
            return
        if not llm_enabled():
            self._app_actions.toast(_("The LLM is switched off. Switch it on in the LLM settings."))
            self._open_llm_settings()
            return
        arguments = dict(
            prompt=self._last_positive,
            wish=self._wish_edit.text(),
            long_prompts=self._model_takes_long_prompts(),
            prompt_mode=self._last_prompt_mode,
            user_tags=self._last_user_tags,
        )
        self._llm_worker.start(lambda cancel: improve_prompt(**arguments, cancel=cancel), self._on_improved)
        self._update_improve_buttons()
        self._status.setText(_("Waiting for the model…"))

    def _model_takes_long_prompts(self) -> bool:
        """Whether the first model chosen in the sidebar reads long prompts."""
        sidebar = self._app.sidebar_panel
        try:
            Model.load_all_if_unloaded()
            models = Model.get_models(
                sidebar.model_tags_entry.text(), default_tag="",
                inpainting=sidebar.inpainting_check.isChecked(),
            )
            return bool(models) and models[0].get_architecture_type().takes_long_prompts()
        except Exception as e:
            logger.debug(f"Could not determine the model's architecture: {e}")
            return False

    def _on_improved(self, outcome) -> None:
        self._update_improve_buttons()
        if isinstance(outcome, Exception):
            self._status.setText(_("No suggestion."))
            self._app_actions.alert(_("LLM Error"), str(outcome), kind="error", master=self)
            return
        self._set_suggestion(outcome)
        self._status.setText(_("The suggestion is ready. Apply or discard it, or ask again."))

    def _set_suggestion(self, text: str) -> None:
        self._suggestion_box.setPlainText(text)
        self._suggestion_panel.setVisible(bool(text))

    def _apply_suggestion(self) -> None:
        suggestion = self._suggestion_box.toPlainText()
        if not suggestion:
            return
        self.stop()
        self._last_positive = suggestion
        self._positive_box.setPlainText(suggestion)
        self._set_suggestion("")
        self._status.setText(_("Applied the suggestion."))

    def _discard_suggestion(self) -> None:
        self._set_suggestion("")
        self._status.setText(_("Discarded the suggestion."))

    def stop(self) -> None:
        """Abandon the running LLM request."""
        if self._llm_worker.stop():
            self._update_improve_buttons()
            self._status.setText(_("Stopped."))

    def _update_improve_buttons(self) -> None:
        running = self._llm_worker.running
        self._improve_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)

    def _copy_text(self, text: str) -> None:
        if not text.strip():
            self._app_actions.toast(_("Nothing to copy. Generate a prompt first."))
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self._app_actions.toast(_("Copied to clipboard"))

    def _save_to_prompt_history(self) -> None:
        if not self._last_positive.strip():
            self._app_actions.toast(_("Generate a prompt first."))
            return
        saved = app_info_cache.add_prompt_history_entry(
            positive_tags=self._last_positive,
            negative_tags=self._last_negative,
            timestamp=datetime.datetime.now().isoformat(),
        )
        if not saved:
            self._app_actions.toast(_("Nothing to save."))
            return
        app_info_cache.store()
        self._app_actions.toast(_("Saved generated prompt to prompt history"))

    def _release(self) -> None:
        """Runs for closeEvent and for Escape, which only calls reject()."""
        self.stop()
        if PromptGeneratorWindow._instance is self:
            PromptGeneratorWindow._instance = None

    def reject(self) -> None:
        self._release()
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._release()
        super().closeEvent(event)
