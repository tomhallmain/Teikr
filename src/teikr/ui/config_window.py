"""ConfigWindow -- editable application settings dialog (PySide6)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from lib.multi_display_qt import SmartDialog
from teikr.ui.app_style import AppStyle
from teikr.ui.cloud_keys_tab import CloudKeysTab
from teikr.config import config
from teikr.globals import SoftwareType
from teikr.ui.llm.llm_settings_tab import LLMSettingsTab
from lib.translations import _

if TYPE_CHECKING:
    from teikr.ui.app_actions import AppActions


class ConfigWindow(SmartDialog):
    """Editable config settings dialog — config-only, no help tab."""

    _instance: Optional["ConfigWindow"] = None

    #: Tab indexes, for select_tab.
    LLM_TAB = 1
    CLOUD_KEYS_TAB = 2

    def __init__(self, parent=None, app_actions: Optional["AppActions"] = None) -> None:
        super().__init__(
            parent=parent,
            position_parent=parent,
            title=_("Config"),
            geometry="1200x700",
        )
        ConfigWindow._instance = self

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet(
            f"QScrollArea {{ background: {AppStyle.BG_COLOR}; border: none; }}"
        )

        viewport = QWidget()
        viewport.setStyleSheet(f"background: {AppStyle.BG_COLOR};")
        self._grid = QGridLayout(viewport)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._grid.setColumnStretch(0, 0)
        self._grid.setColumnStretch(1, 1)
        self._grid.setContentsMargins(8, 8, 8, 8)
        self._grid.setVerticalSpacing(4)
        self._row = 0

        scroll.setWidget(viewport)
        self._tabs = QTabWidget()
        self._tabs.addTab(scroll, _("General"))
        self._llm_tab = LLMSettingsTab()
        self._tabs.addTab(self._llm_tab, _("LLM"))
        self._cloud_keys_tab = CloudKeysTab()
        self._tabs.addTab(self._cloud_keys_tab, _("Cloud Backends"))
        outer.addWidget(self._tabs, stretch=1)

        # ── Backend URLs ──────────────────────────────────────────────
        self._add_section(_("Backend URLs"))
        self._le_comfyui_url = self._add_entry(
            _("ComfyUI URL"), str(config.comfyui_url or ""),
        )
        self._le_sd_webui_url = self._add_entry(
            _("SD WebUI URL"), str(config.sd_webui_url or ""),
        )
        self._le_forge_url = self._add_entry(
            _("Forge URL"), str(config.forge_url or ""),
        )
        self._le_sdnext_url = self._add_entry(
            _("SDNext URL"), str(config.sdnext_url or ""),
        )
        self._le_swarmui_url = self._add_entry(
            _("SwarmUI URL"), str(config.swarmui_url or ""),
        )
        self._le_invokeai_url = self._add_entry(
            _("InvokeAI URL"), str(config.invokeai_url or ""),
        )
        self._le_fooocus_url = self._add_entry(
            _("Fooocus URL"), str(config.fooocus_url or ""),
        )

        # ── Path Variables ────────────────────────────────────────────
        self._add_section(_("Path Variables"))
        self._add_note(_(
            "A path below can start with {NAME}, e.g. {EXTERNAL_DRIVE}\\models, "
            "to use the value of the path variable NAME. To move every such "
            "path to another drive, change the variable. Blank removes it."
        ))
        self._path_variable_entries: dict[str, QLineEdit] = {}
        for name, value in sorted(config.path_variables.items()):
            self._path_variable_entries[name] = self._add_entry("{" + name + "}", value)
        self._le_new_path_variable_name = self._add_entry(_("New Variable Name"), "")
        self._le_new_path_variable_value = self._add_entry(_("New Variable Value"), "")

        # ── Save Paths ────────────────────────────────────────────────
        self._add_section(_("Save Paths"))
        self._le_sd_webui_save_path = self._add_entry(
            _("SD WebUI Save Path"), config.configured_text("sd_webui_save_path"),
        )
        self._le_forge_save_path = self._add_entry(
            _("Forge Save Path"), config.configured_text("forge_save_path"),
        )
        self._le_sdnext_save_path = self._add_entry(
            _("SDNext Save Path"), config.configured_text("sdnext_save_path"),
        )
        self._le_swarmui_save_path = self._add_entry(
            _("SwarmUI Save Path"), config.configured_text("swarmui_save_path"),
        )
        self._le_invokeai_save_path = self._add_entry(
            _("InvokeAI Save Path"), config.configured_text("invokeai_save_path"),
        )
        self._le_fooocus_save_path = self._add_entry(
            _("Fooocus Save Path"), config.configured_text("fooocus_save_path"),
        )

        # ── Directories ───────────────────────────────────────────────
        self._add_section(_("Directories"))
        self._le_models_dir = self._add_entry(
            _("Models Directory"), config.configured_text("models_dir"),
        )
        self._le_img_dir = self._add_entry(
            _("Image Output Directory"), config.configured_text("img_dir"),
        )
        self._le_img_temps_dir = self._add_entry(
            _("Image Temps Directory"), config.configured_text("img_temps_dir"),
        )
        self._le_ipadapter_dir = self._add_entry(
            _("IPAdapter Directory"), config.configured_text("ipadapter_dir"),
        )
        self._le_comfyui_loc = self._add_entry(
            _("ComfyUI Location"), config.configured_text("comfyui_loc"),
        )
        self._le_sd_webui_loc = self._add_entry(
            _("SD WebUI Location"), config.configured_text("sd_webui_loc"),
        )
        self._le_sd_prompt_reader_loc = self._add_entry(
            _("SD Prompt Reader Location"), config.configured_text("sd_prompt_reader_loc"),
        )
        self._le_image_searcher_dir2 = self._add_entry(
            _("Image Searcher Directory 2"), config.configured_text("image_searcher_dir2"),
        )

        # ── Start commands ────────────────────────────────────────────
        self._add_section(_("Start Commands"))
        self._add_note(_(
            "Blank leaves that software unstarted. "
            "The command runs in its location folder."
        ))
        stored_commands = (
            config.backend_launch_commands
            if isinstance(config.backend_launch_commands, dict)
            else {}
        )
        labels = {
            SoftwareType.ComfyUI: _("ComfyUI Start Command"),
            SoftwareType.SDWebUI: _("SD WebUI Start Command"),
            SoftwareType.Forge: _("Forge Start Command"),
            SoftwareType.SDNext: _("SDNext Start Command"),
            SoftwareType.SwarmUI: _("SwarmUI Start Command"),
            SoftwareType.InvokeAI: _("InvokeAI Start Command"),
            SoftwareType.Fooocus: _("Fooocus Start Command"),
        }
        self._launch_entries: dict[str, QLineEdit] = {}
        for software in SoftwareType.local_types():
            current = stored_commands.get(software.name)
            self._launch_entries[software.name] = self._add_entry(
                labels[software],
                "" if current is None else str(current),
            )

        # ── UI ────────────────────────────────────────────────────────
        self._add_section(_("UI"))
        self._le_foreground_color = self._add_entry(
            _("Foreground Color"), str(config.foreground_color or ""),
        )
        self._le_background_color = self._add_entry(
            _("Background Color"), str(config.background_color or ""),
        )
        self._le_ui_scale_factor = self._add_entry(
            _("UI Scale Factor"), str(config.ui_scale_factor),
        )
        self._le_locale = self._add_entry(
            _("Locale"), str(config.locale or ""),
        )

        # ── Behavior ──────────────────────────────────────────────────
        self._add_section(_("Behavior"))
        self._cb_blacklist_prevent = self._add_checkbox(
            _("Blacklist Prevents Execution"), config.blacklist_prevent_execution,
        )
        self._cb_purge_blacklisted = self._add_checkbox(
            _("Purge Blacklisted Prompts from History"), config.purge_blacklisted_prompt_history,
        )
        self._cb_save_last_prompt = self._add_checkbox(
            _("Save Last Prompt"), config.save_last_prompt,
        )
        self._cb_delay_after_single = self._add_checkbox(
            _("Delay After Single Run"), config.delay_after_single_run,
        )
        self._cb_force_delay = self._add_checkbox(
            _("Force Delay"), config.force_delay,
        )
        self._cb_debug = self._add_checkbox(
            _("Debug Mode"), config.debug,
        )
        self._cb_encrypt_log_file = self._add_checkbox(
            _("Encrypt Log File"), config.encrypt_log_file,
        )
        self._cb_print_settings = self._add_checkbox(
            _("Print Settings on Start"), config.print_settings,
        )
        self._le_max_threads = self._add_entry(
            _("Max Executor Threads"), str(config.max_executor_threads),
        )
        self._le_queue_pause_after_failures = self._add_entry(
            _("Pause Queue After Failures in a Row (0 = never)"),
            str(config.queue_pause_after_failures),
        )

        # ── Server ────────────────────────────────────────────────────
        self._add_section(_("Server"))
        self._le_server_host = self._add_entry(
            _("Server Host"), str(config.server_host or ""),
        )
        self._le_server_port = self._add_entry(
            _("Server Port"), str(config.server_port),
        )
        self._le_server_password = self._add_entry(
            _("Server Password"), str(config.server_password or ""),
        )

        # ── Dictionary Override ───────────────────────────────────────
        self._add_section(_("Dictionary Override"))
        self._le_override_dict_path = self._add_entry(
            _("Override Dictionary Path"), config.configured_text("override_dictionary_path"),
        )
        self._cb_override_dict_append = self._add_checkbox(
            _("Append to Default Dictionary"), config.override_dictionary_append,
        )
        self._cb_nsfw_urban_dictionary = self._add_checkbox(
            _("Use Urban Dictionary Corpus in NSFW Modes"), config.nsfw_urban_dictionary,
        )

        # ── Similarity Check ──────────────────────────────────────────
        self._add_section(_("Similarity Check"))
        self._le_clip_model_path = self._add_entry(
            _("CLIP Model Path"),
            config.configured_text("clip_model_path"),
        )

        # ── Reference Similarity ([[~a,b]] choice sets) ───────────────
        self._add_section(_("Reference Image Similarity"))
        self._le_reference_similarity_model = self._add_entry(
            _("Image-Text Model (Hugging Face ID, Folder or .pt File)"),
            config.configured_text("reference_similarity_model"),
        )
        self._le_reference_similarity_template = self._add_entry(
            _("Option Template ({0} is the Option)"),
            str(config.reference_similarity_prompt_template or ""),
        )
        self._le_reference_similarity_device = self._add_entry(
            _("Device (cpu, cuda or auto)"),
            str(config.reference_similarity_device or ""),
        )

        # ── Save bar (always visible) ─────────────────────────────────
        save_bar = QWidget()
        save_bar.setStyleSheet(
            f"background: {AppStyle.BG_COLOR}; "
            f"border-top: 1px solid {AppStyle.BORDER_COLOR};"
        )
        save_layout = QHBoxLayout(save_bar)
        save_layout.setContentsMargins(8, 6, 8, 6)

        path_label = QLabel(config.config_path)
        path_label.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; font-size: 10px; border: none;"
        )
        save_layout.addWidget(path_label, stretch=1)

        self._save_btn = QPushButton(_("Save Config"))
        self._save_btn.setStyleSheet(
            f"QPushButton {{ color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_INPUT}; "
            f"border: 1px solid {AppStyle.BORDER_COLOR}; padding: 4px 16px; }}"
            f"QPushButton:hover {{ background: {AppStyle.BG_BUTTON_HOVER}; }}"
        )
        self._save_btn.clicked.connect(self._save_config)
        save_layout.addWidget(self._save_btn)

        outer.addWidget(save_bar)

        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        shortcut.activated.connect(self.close)
        # The launcher constructs the window and does not show it. Every other
        # secondary window shows itself; without this the dialog stays hidden
        # and the click logs nothing.
        self.show()

    def closeEvent(self, event) -> None:
        ConfigWindow._instance = None
        super().closeEvent(event)

    def select_tab(self, index: int) -> None:
        self._tabs.setCurrentIndex(index)

    # ------------------------------------------------------------------
    # Save logic
    # ------------------------------------------------------------------
    def _save_config(self) -> None:
        """Collect widget values and delegate validation + persistence."""
        checkbox_fields: list[tuple[str, str]] = [
            ("_cb_blacklist_prevent",     "blacklist_prevent_execution"),
            ("_cb_purge_blacklisted",     "purge_blacklisted_prompt_history"),
            ("_cb_save_last_prompt",      "save_last_prompt"),
            ("_cb_delay_after_single",    "delay_after_single_run"),
            ("_cb_force_delay",           "force_delay"),
            ("_cb_debug",                 "debug"),
            ("_cb_encrypt_log_file",      "encrypt_log_file"),
            ("_cb_print_settings",        "print_settings"),
            ("_cb_override_dict_append",  "override_dictionary_append"),
            ("_cb_nsfw_urban_dictionary", "nsfw_urban_dictionary"),
        ]
        entry_fields: list[tuple[str, str]] = [
            ("_le_comfyui_url",           "comfyui_url"),
            ("_le_sd_webui_url",          "sd_webui_url"),
            ("_le_forge_url",             "forge_url"),
            ("_le_sdnext_url",            "sdnext_url"),
            ("_le_swarmui_url",           "swarmui_url"),
            ("_le_invokeai_url",          "invokeai_url"),
            ("_le_fooocus_url",           "fooocus_url"),
            ("_le_sd_webui_save_path",    "sd_webui_save_path"),
            ("_le_forge_save_path",       "forge_save_path"),
            ("_le_sdnext_save_path",      "sdnext_save_path"),
            ("_le_swarmui_save_path",     "swarmui_save_path"),
            ("_le_invokeai_save_path",    "invokeai_save_path"),
            ("_le_fooocus_save_path",     "fooocus_save_path"),
            ("_le_models_dir",            "models_dir"),
            ("_le_img_dir",               "img_dir"),
            ("_le_img_temps_dir",         "img_temps_dir"),
            ("_le_ipadapter_dir",         "ipadapter_dir"),
            ("_le_comfyui_loc",           "comfyui_loc"),
            ("_le_sd_webui_loc",          "sd_webui_loc"),
            ("_le_sd_prompt_reader_loc",  "sd_prompt_reader_loc"),
            ("_le_image_searcher_dir2",   "image_searcher_dir2"),
            ("_le_foreground_color",      "foreground_color"),
            ("_le_background_color",      "background_color"),
            ("_le_ui_scale_factor",       "ui_scale_factor"),
            ("_le_locale",                "locale"),
            ("_le_max_threads",           "max_executor_threads"),
            ("_le_queue_pause_after_failures", "queue_pause_after_failures"),
            ("_le_server_host",           "server_host"),
            ("_le_server_port",           "server_port"),
            ("_le_server_password",       "server_password"),
            ("_le_override_dict_path",    "override_dictionary_path"),
            ("_le_clip_model_path",       "clip_model_path"),
            ("_le_reference_similarity_model",    "reference_similarity_model"),
            ("_le_reference_similarity_template", "reference_similarity_prompt_template"),
            ("_le_reference_similarity_device",   "reference_similarity_device"),
        ]

        raw: dict[str, object] = {}
        for widget_attr, config_key in checkbox_fields:
            raw[config_key] = getattr(self, widget_attr).isChecked()
        for widget_attr, config_key in entry_fields:
            raw[config_key] = getattr(self, widget_attr).text()

        commands = {}
        for name, entry in self._launch_entries.items():
            text = entry.text().strip()
            commands[name] = text or None
        if isinstance(config.backend_launch_commands, dict):
            for name, command in config.backend_launch_commands.items():
                if name not in commands:
                    commands[name] = command
        raw["backend_launch_commands"] = commands

        path_variables = {}
        for name, entry in self._path_variable_entries.items():
            if entry.text().strip():
                path_variables[name] = entry.text().strip()
        new_name = self._le_new_path_variable_name.text().strip().strip("{}")
        new_value = self._le_new_path_variable_value.text().strip()
        if new_name or new_value:
            if not (new_name and new_value):
                QMessageBox.warning(
                    self,
                    _("Config Validation Error"),
                    _("A new path variable needs both a name and a value."),
                )
                return
            path_variables[new_name] = new_value
        raw["path_variables"] = path_variables

        save_llm = self._llm_tab.is_modified()
        if save_llm:
            problem = self._llm_tab.check()
            if problem != "":
                self.select_tab(self.LLM_TAB)
                if problem:
                    QMessageBox.warning(self, _("Config Validation Error"), problem)
                return
            raw.update(self._llm_tab.values())

        reference_similarity_keys = (
            "reference_similarity_model",
            "reference_similarity_prompt_template",
            "reference_similarity_device",
        )
        previous_reference_similarity = [getattr(config, k, None) for k in reference_similarity_keys]
        previous_clip_model_path = getattr(config, "clip_model_path", None)
        try:
            errors = config.apply_and_persist(raw)
        except Exception as exc:
            QMessageBox.critical(
                self,
                _("Save Failed"),
                _("Could not write config file:\n\n") + str(exc),
            )
            return

        if errors:
            QMessageBox.warning(
                self,
                _("Config Validation Error"),
                _("Fix these fields before saving:\n\n") + "\n".join(errors),
            )
            return

        if [getattr(config, k, None) for k in reference_similarity_keys] != previous_reference_similarity:
            # The next [[~...]] set loads the model from the new settings.
            from teikr.prompts.reference_similarity import ReferenceSimilarityEngine
            ReferenceSimilarityEngine.reset()

        if getattr(config, "clip_model_path", None) != previous_clip_model_path:
            from teikr.prompts.blacklist import Blacklist
            Blacklist.rebuild_similarity_engine()

        failed_tab = None
        if save_llm and not self._llm_tab.save_key():
            failed_tab = self.LLM_TAB
        if not self._cloud_keys_tab.save_keys():
            failed_tab = self.CLOUD_KEYS_TAB
        if failed_tab is not None:
            self.select_tab(failed_tab)
            QMessageBox.warning(
                self,
                _("Config Saved"),
                _("The settings were saved, but a stored API key could not be changed. See the log for details."),
            )
            return

        QMessageBox.information(
            self,
            _("Config Saved"),
            _("Settings saved successfully.\n\n"
              "Some changes (directories, URLs, UI scale, locale) "
              "require restarting the application to take full effect."),
        )

    # ------------------------------------------------------------------
    # Widget builders
    # ------------------------------------------------------------------
    def _add_section(self, text: str) -> None:
        title = QLabel(text)
        title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        title.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR}; "
            f"font-weight: bold; padding-top: 10px; padding-bottom: 2px;"
        )
        self._grid.addWidget(title, self._row, 0, 1, 2)
        self._row += 1

    def _add_note(self, text: str) -> None:
        note = QLabel(text)
        note.setWordWrap(True)
        note.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};"
        )
        self._grid.addWidget(note, self._row, 0, 1, 2)
        self._row += 1

    def _add_entry(self, label_text: str, initial: str) -> QLineEdit:
        lbl = QLabel(label_text)
        lbl.setFixedWidth(220)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};"
        )
        entry = QLineEdit(initial)
        # Wide enough to edit a full install path.
        entry.setMinimumWidth(720)
        entry.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        entry.setStyleSheet(
            f"QLineEdit {{ color: {AppStyle.FG_COLOR}; "
            f"background: {AppStyle.BG_INPUT}; "
            f"border: 1px solid {AppStyle.BORDER_COLOR}; "
            f"padding: 2px 4px; }}"
        )
        self._grid.addWidget(
            lbl, self._row, 0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        )
        self._grid.addWidget(entry, self._row, 1)
        self._row += 1
        return entry

    def _add_checkbox(self, label_text: str, initial: bool) -> QCheckBox:
        lbl = QLabel(label_text)
        lbl.setFixedWidth(220)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};"
        )
        cb = QCheckBox()
        cb.setChecked(initial)
        cb.setStyleSheet(
            f"QCheckBox {{ color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR}; }}"
        )
        self._grid.addWidget(
            lbl, self._row, 0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        )
        self._grid.addWidget(
            cb, self._row, 1,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        )
        self._row += 1
        return cb
