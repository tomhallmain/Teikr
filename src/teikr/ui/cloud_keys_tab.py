"""The Config window's tab for the cloud backends' API keys."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QGridLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from lib.translations import _
from teikr.generators.cloud_api_key import CLOUD_BACKENDS, get_cloud_api_key, set_cloud_api_key
from teikr.ui.app_style import AppStyle


class CloudKeysTab(QWidget):
    """The stored keys are never shown, only whether there is one."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # Without it a QWidget subclass does not paint the stylesheet's background.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(AppStyle.get_stylesheet())
        self.key_edits: dict[str, QLineEdit] = {}
        self.remove_checks: dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(_("API keys of the cloud backends. They are stored encrypted.")))
        grid = QGridLayout()
        for row, (backend, display_name) in enumerate(CLOUD_BACKENDS.items()):
            grid.addWidget(QLabel(display_name), row, 0)
            edit = QLineEdit()
            edit.setEchoMode(QLineEdit.EchoMode.Password)
            grid.addWidget(edit, row, 1)
            check = QCheckBox(_("Delete the stored API key"))
            check.setEnabled(False)
            grid.addWidget(check, row, 2)
            self.key_edits[backend] = edit
            self.remove_checks[backend] = check
        layout.addLayout(grid)
        layout.addStretch()

    def showEvent(self, event) -> None:  # noqa: N802
        # Read only now: decrypting the keys would slow down opening the window.
        self.refresh()
        super().showEvent(event)

    def refresh(self) -> None:
        for backend, edit in self.key_edits.items():
            try:
                stored = bool(get_cloud_api_key(backend))
                hint = _("stored; blank keeps it") if stored else _("none stored")
            except Exception as e:
                stored, hint = True, str(e)
            edit.setPlaceholderText(hint)
            self.remove_checks[backend].setEnabled(stored)

    def save_keys(self) -> bool:
        """Store the entered keys and delete the checked ones. False if one
        could not be changed; its entry then stays."""
        changed = False
        all_saved = True
        for backend, edit in self.key_edits.items():
            key = edit.text().strip()
            check = self.remove_checks[backend]
            if not key and not check.isChecked():
                continue
            changed = True
            if set_cloud_api_key(backend, key):
                edit.clear()
                check.setChecked(False)
            else:
                all_saved = False
        if changed:
            self.refresh()
        return all_saved
