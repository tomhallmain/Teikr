"""The Config window's LLM tab: on/off, backend, address, models, API key and
limits, with a connection test. The window saves the values to config.json
together with its own; the API key goes to the encrypted store."""

import threading
from typing import Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from extensions.llm import LLMClient, LLMResponseException, LLMSettings, LLMUnavailable
from extensions.llm.settings import (
    BACKEND_ANTHROPIC,
    BACKEND_OLLAMA,
    BACKEND_OPENAI_COMPATIBLE,
    DEFAULT_BASE_URLS,
)
from lib.translations import _
from teikr.config import Config, config
from teikr.llm.api_key import get_api_key, set_api_key, stored_key_problem
from teikr.llm.settings import (
    DEFAULT_OLLAMA_MODEL,
    PURPOSE_PROMPT,
    llm_settings_from_config,
    server_id,
)
from teikr.ui.app_style import AppStyle

#: The keys this tab edits. The others are set in config.json only.
_KEYS = (
    "llm_enabled",
    "llm_backend",
    "llm_base_url",
    "llm_model_name",
    "llm_image_model",
    "llm_timeout_seconds",
    "llm_context_length",
    "llm_keep_alive",
    "llm_daily_request_limit",
)


def backend_label(backend: str) -> str:
    return {
        BACKEND_OLLAMA: _("Ollama"),
        BACKEND_OPENAI_COMPATIBLE: _("OpenAI-compatible (Basalt, llama.cpp, LM Studio, vLLM)"),
        BACKEND_ANTHROPIC: _("Anthropic (Claude, paid)"),
    }.get(backend, backend)


def server_lists_model(models: list, model: str) -> bool:
    """Ollama lists "mistral" as "mistral:latest"; both spellings match."""
    return model in models or f"{model}:latest" in models


def check_server(settings: LLMSettings) -> dict:
    """Ask the server for its state and models; generates no text."""
    client = LLMClient(settings)
    result = {"settings": settings, "health": client.health(use_cache=False), "models": None, "error": ""}
    if result["health"].reachable:
        try:
            result["models"] = client.list_models()
        except LLMResponseException as e:
            result["error"] = str(e)
    return result


def _int_or_default(values: dict, key: str) -> int:
    """config.json can hold anything here, and the tab has to open to correct it."""
    try:
        return int(values[key])
    except (TypeError, ValueError, OverflowError):
        return Config.LLM_DEFAULTS[key]


class _TestSignals(QObject):
    """Marshal the connection test's result back onto the GUI thread."""
    finished = Signal(object)
    failed = Signal(str)


class LLMSettingsTab(QWidget):
    """Saving takes three steps, so that the window writes config.json once:
    ``check`` the entries, write ``values()``, then ``save_key``."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # Without it a QWidget subclass does not paint the stylesheet's background.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(AppStyle.get_stylesheet())
        self._signals = _TestSignals()
        self._signals.finished.connect(self._on_test_finished)
        self._signals.failed.connect(self._on_test_failed)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.enabled_check = QCheckBox(_("Use an LLM"))
        form.addRow("", self.enabled_check)

        self.backend_combo = QComboBox()
        for backend in (BACKEND_OLLAMA, BACKEND_OPENAI_COMPATIBLE, BACKEND_ANTHROPIC):
            self.backend_combo.addItem(backend_label(backend), backend)
        form.addRow(_("Backend"), self.backend_combo)

        self.base_url_edit = QLineEdit()
        form.addRow(_("Server URL (blank = default)"), self.base_url_edit)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        form.addRow(_("Model"), self.model_combo)

        self.image_model_combo = QComboBox()
        self.image_model_combo.setEditable(True)
        self.image_model_combo.lineEdit().setPlaceholderText(_("blank = the model above"))
        self.image_model_combo.setToolTip(_("Has to be a model that can read images."))
        form.addRow(_("Model for images"), self.image_model_combo)

        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow(_("API key"), self.api_key_edit)
        self.remove_key_check = QCheckBox(_("Delete the stored API key"))
        form.addRow("", self.remove_key_check)

        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(5, 3600)
        self.timeout_spin.setSuffix(_(" s"))
        self.timeout_spin.setToolTip(_("Models that reason before answering get at least 300 seconds."))
        form.addRow(_("Timeout"), self.timeout_spin)

        self.context_spin = QSpinBox()
        self.context_spin.setRange(0, 2_000_000)
        self.context_spin.setSingleStep(1024)
        self.context_spin.setSpecialValueText(_("Model default"))
        self.context_spin.setToolTip(_("Context size in tokens. Raise it if responses are cut off."))
        form.addRow(_("Context size (Ollama)"), self.context_spin)

        self.keep_alive_edit = QLineEdit()
        self.keep_alive_edit.setPlaceholderText(_("e.g. 10m, or -1 to keep the model loaded"))
        self.keep_alive_edit.setToolTip(_(
            "0 frees the video memory for image generation after every request; "
            "the model is then loaded again for each one."
        ))
        form.addRow(_("Keep model loaded (Ollama)"), self.keep_alive_edit)

        self.daily_limit_spin = QSpinBox()
        self.daily_limit_spin.setRange(0, 100_000)
        self.daily_limit_spin.setSpecialValueText(_("No limit"))
        self.daily_limit_spin.setToolTip(_("Applies to servers on other machines only."))
        form.addRow(_("Requests per day"), self.daily_limit_spin)
        layout.addLayout(form)

        self.remote_label = QLabel(_(
            "This server is on another machine: prompt texts and images are sent there."
        ))
        self.remote_label.setWordWrap(True)
        layout.addWidget(self.remote_label)

        self.test_btn = QPushButton(_("Test Connection"))
        self.test_btn.clicked.connect(self._on_test_clicked)
        layout.addWidget(self.test_btn)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.defaults_btn = QPushButton(_("Restore LLM Defaults"))
        self.defaults_btn.clicked.connect(lambda: self._load(Config.LLM_DEFAULTS))
        layout.addWidget(self.defaults_btn)
        layout.addStretch()

        # As configured rather than as shown: an unusable value that a field
        # replaced with a usable one counts as modified, so saving corrects it.
        self._saved_values = {key: getattr(config, key) for key in _KEYS}
        self._load(self._saved_values)
        self.backend_combo.currentIndexChanged.connect(self._on_server_changed)
        self.base_url_edit.textChanged.connect(self._on_server_changed)

    # -- Fields -----------------------------------------------------------------

    def _load(self, values: dict):
        self.enabled_check.setChecked(values["llm_enabled"] is True)
        index = self.backend_combo.findData(str(values["llm_backend"]).strip().lower())
        self.backend_combo.setCurrentIndex(max(index, 0))
        self.base_url_edit.setText(str(values["llm_base_url"]))
        self.model_combo.setEditText(str(values["llm_model_name"]))
        self.image_model_combo.setEditText(str(values["llm_image_model"]))
        self.timeout_spin.setValue(_int_or_default(values, "llm_timeout_seconds"))
        self.context_spin.setValue(_int_or_default(values, "llm_context_length"))
        self.keep_alive_edit.setText(str(values["llm_keep_alive"]))
        self.daily_limit_spin.setValue(_int_or_default(values, "llm_daily_request_limit"))
        self._on_server_changed()

    def values(self) -> dict:
        return {
            "llm_enabled": self.enabled_check.isChecked(),
            "llm_backend": self.backend_combo.currentData(),
            "llm_base_url": self.base_url_edit.text().strip(),
            "llm_model_name": self.model_combo.currentText().strip(),
            "llm_image_model": self.image_model_combo.currentText().strip(),
            "llm_timeout_seconds": self.timeout_spin.value(),
            "llm_context_length": self.context_spin.value(),
            "llm_keep_alive": self.keep_alive_edit.text().strip(),
            "llm_daily_request_limit": self.daily_limit_spin.value(),
        }

    def _entered_settings(self, api_key: str = "") -> LLMSettings:
        """The fields as settings. Raises LLMUnavailable for invalid values."""
        values = self.values()
        return llm_settings_from_config(
            PURPOSE_PROMPT,
            backend=values["llm_backend"],
            base_url=values["llm_base_url"] or None,
            model=values["llm_model_name"],
            timeout_seconds=values["llm_timeout_seconds"],
            context_length=values["llm_context_length"],
            keep_alive=values["llm_keep_alive"],
            daily_request_limit=values["llm_daily_request_limit"],
            api_key=api_key,
        )

    def _on_server_changed(self, *_args):
        backend = self.backend_combo.currentData()
        is_ollama = backend == BACKEND_OLLAMA
        self.base_url_edit.setPlaceholderText(DEFAULT_BASE_URLS[backend])
        self.context_spin.setEnabled(is_ollama)
        self.keep_alive_edit.setEnabled(is_ollama)

        # Only the server matters here, so an invalid value elsewhere in
        # config.json does not keep the tab from opening.
        settings = LLMSettings(backend=backend, base_url=self.base_url_edit.text())
        if is_ollama:
            model_hint = DEFAULT_OLLAMA_MODEL
        elif settings.is_remote:
            model_hint = _("required for this server")
        else:
            model_hint = _("blank = first model the server lists")
        self.model_combo.lineEdit().setPlaceholderText(model_hint)
        self.daily_limit_spin.setEnabled(settings.is_remote)
        self.remote_label.setVisible(settings.is_remote)
        has_key = bool(get_api_key(server_id(settings)))
        if has_key:
            key_hint = _("stored for this server; blank keeps it")
        else:
            key_hint = stored_key_problem() or _("none stored for this server")
        self.api_key_edit.setPlaceholderText(key_hint)
        can_remove = has_key or bool(stored_key_problem())
        self.remove_key_check.setEnabled(can_remove)
        if not can_remove:
            self.remove_key_check.setChecked(False)

    # -- Connection test --------------------------------------------------------

    def _on_test_clicked(self):
        """Test the server in the fields, saved or not."""
        try:
            settings = self._entered_settings()
            api_key = self.api_key_edit.text().strip() or get_api_key(server_id(settings))
            settings = self._entered_settings(api_key)
        except LLMUnavailable as e:
            self.status_label.setText(str(e))
            return
        self.test_btn.setEnabled(False)
        self.status_label.setText(_("Testing {0}...").format(settings.resolved_base_url))
        signals = self._signals

        def run_worker():
            try:
                signal, value = signals.finished, check_server(settings)
            except Exception as e:
                signal, value = signals.failed, str(e)
            try:
                signal.emit(value)
            except RuntimeError:
                pass  # The window was destroyed meanwhile.

        threading.Thread(target=run_worker, name="llm-settings-test", daemon=True).start()

    def _on_test_failed(self, message: str):
        self.test_btn.setEnabled(True)
        self.status_label.setText(_("Test failed: {0}").format(message))

    def _on_test_finished(self, result: dict):
        self.test_btn.setEnabled(True)
        health, models, settings = result["health"], result["models"], result["settings"]
        if not health.reachable:
            self.status_label.setText(_("Not reachable: {0}").format(health.detail))
            return
        lines = [_("Reachable.") if health.ready else _("Reachable, but not ready: {0}").format(health.detail)]
        if models is None:
            if health.ready:
                lines.append(_("Could not list models: {0}").format(result["error"]))
        elif not models:
            lines.append(_("The server lists no models."))
        else:
            for combo in (self.model_combo, self.image_model_combo):
                current = combo.currentText()
                combo.clear()
                combo.addItems(models)
                combo.setEditText(current)
            lines.append(_("Models: {0}").format(", ".join(models)))
            for model in dict.fromkeys((settings.model, self.image_model_combo.currentText().strip())):
                if model and not server_lists_model(models, model):
                    lines.append(_("The model \"{0}\" is not among them.").format(model))
        self.status_label.setText("\n".join(lines))

    # -- Save -------------------------------------------------------------------

    def is_modified(self) -> bool:
        """Whether there is anything to save. Unchanged entries are left out of
        a save, so an unusable value the tab does not show cannot block it."""
        return (self.values() != self._saved_values
                or bool(self.api_key_edit.text().strip())
                or self.remove_key_check.isChecked())

    def check(self) -> Optional[str]:
        """What is wrong with the entries, "" if nothing is. None when the user
        declined to use a server on another machine."""
        try:
            settings = self._entered_settings()
        except LLMUnavailable as e:
            return str(e)
        if settings.is_remote and not settings.model:
            return _("A server on another machine needs a model name. Test Connection lists its models.")
        return "" if self._confirm_server(settings) else None

    def _confirm_server(self, settings: LLMSettings) -> bool:
        """Ask before a server on another machine is entered for the first time."""
        if not settings.is_remote:
            return True
        try:
            saved = server_id(LLMSettings(backend=config.llm_backend, base_url=config.llm_base_url))
        except (AttributeError, TypeError, ValueError):
            saved = ""
        if server_id(settings) == saved:
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, _("LLM Settings"),
            _("{0} is on another machine. Prompt texts and images are sent there, and the "
              "provider may charge for each request. Use this server?").format(settings.resolved_base_url),
            buttons.Yes | buttons.No, buttons.No,
        )
        return answer == buttons.Yes

    def save_key(self) -> bool:
        """Store the entered key, once the values are saved. A key stored for
        another server is deleted along with the change; one that cannot be read
        stays until its deletion is asked for, since it may be readable in
        another build. False if the store could not be changed."""
        self._saved_values = self.values()
        server = server_id(self._entered_settings())
        new_key = self.api_key_edit.text().strip()
        if new_key or self.remove_key_check.isChecked():
            saved = set_api_key(server, new_key)
        elif get_api_key(server) or stored_key_problem():
            saved = True
        else:
            saved = set_api_key(server, "")
        if saved:
            self.api_key_edit.clear()
            self.remove_key_check.setChecked(False)
            self._on_server_changed()
        return saved
