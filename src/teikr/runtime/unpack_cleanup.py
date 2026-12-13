"""Removes folders older builds unpacked to.

A onefile build unpacks to ``<app data>/unpacked/<prefix>-<build id>``
(``build_exe.py``), one folder per build and executable, and Nuitka never
removes them. Folders of the running build's own id are kept, the other
executable's included. A build runs its executable from its own folder, so a
folder holding the executable of a running process is skipped. On Windows each
folder is also renamed before it is deleted, which Windows refuses while a
running exe holds files in it; macOS and Linux allow that rename, so there
the process check alone decides, and nothing is removed when processes
cannot be listed.
"""

import os
import shutil
import stat
import sys
from typing import Optional

from lib.logging_setup import LEGACY_APP_DATA_FOLDERS, get_logger
from lib.translations import _
from teikr.app_paths import IS_BUILD, RESOURCE_ROOT

logger = get_logger("runtime.unpack_cleanup")

#: The unpack folder prefixes build_exe.py gives its two executables.
UNPACK_DIR_PREFIXES = ("teikr-headless-", "teikr-")
#: Those of the builds made under the former name, SD Runner, whose folders are
#: removed the same way.
LEGACY_UNPACK_DIR_PREFIXES = ("sdrunner-headless-", "sdrunner-")
_REMOVING_SUFFIX = ".removing"
_IS_WINDOWS = sys.platform == "win32"


def _normalize(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def _build_id(name: str) -> Optional[str]:
    """The build id in an unpack folder's name, or None for another folder."""
    if name.endswith(_REMOVING_SUFFIX):
        name = name[:-len(_REMOVING_SUFFIX)]
    # The longer prefix of each pair comes first: a name is matched against the
    # first that fits.
    for prefix in UNPACK_DIR_PREFIXES + LEGACY_UNPACK_DIR_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return None


def _is_same_folder(a: str, b: str) -> bool:
    """Whether *a* and *b* are one folder. On Windows the build can see its own
    folder under its 8.3 short name while os.listdir returns the long one, so a
    string comparison alone would miss it."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return _normalize(a) == _normalize(b)


def _running_executables() -> Optional[set]:
    """Normalized executable paths of the running processes this user can
    see, or None when they cannot be listed."""
    try:
        import psutil
    except ImportError:
        return None
    try:
        # A process this user may not inspect reports exe as None.
        return {_normalize(p.info["exe"]) for p in psutil.process_iter(["exe"]) if p.info.get("exe")}
    except Exception as e:
        logger.warning(_("Could not list running processes: {0}").format(e))
        return None


def _holds_running_executable(folder: str, executables: set) -> bool:
    prefix = _normalize(folder) + os.sep
    return any(exe.startswith(prefix) for exe in executables)


def remove_stale_unpack_dirs(resource_root: str = RESOURCE_ROOT, is_build: bool = IS_BUILD) -> list:
    """Delete unpack folders of other builds; returns the paths removed."""
    if not is_build:
        return []
    parent = os.path.dirname(os.path.normpath(resource_root))
    current_id = _build_id(os.path.basename(os.path.normpath(resource_root)))
    if os.path.basename(parent) != "unpacked" or current_id is None:
        logger.warning(_("Not cleaning up old build folders: {0} is not an unpack folder").format(resource_root))
        return []
    executables = _running_executables()
    if executables is None:
        if not _IS_WINDOWS:
            logger.info(_("Not cleaning up old build folders: running processes cannot be listed"))
            return []
        executables = set()  # the rename alone guards running builds
    removed = _remove_stale_in(parent, resource_root, current_id, executables)
    # Builds made before the app data folder was renamed unpacked under the old
    # one. Their folders go the same way, and the old app data folder with them
    # once nothing is left in it; a folder still holding anything stays.
    app_data_base = os.path.dirname(os.path.dirname(parent))
    for legacy_name in LEGACY_APP_DATA_FOLDERS:
        legacy_folder = os.path.join(app_data_base, legacy_name)
        legacy_unpacked = os.path.join(legacy_folder, "unpacked")
        if not os.path.isdir(legacy_unpacked):
            continue
        removed += _remove_stale_in(legacy_unpacked, resource_root, current_id, executables)
        for folder in (legacy_unpacked, legacy_folder):
            try:
                os.rmdir(folder)
            except OSError:
                break
    return removed


def _remove_stale_in(parent: str, resource_root: str, current_id: str, executables: set) -> list:
    """Delete the unpack folders in *parent* of builds other than *current_id*,
    and every folder marked for removal, whatever its build."""
    try:
        names = sorted(os.listdir(parent))
    except OSError as e:
        logger.error(_("Could not list {0}: {1}").format(parent, e))
        return []
    removed = []
    for name in names:
        path = os.path.join(parent, name)
        build_id = _build_id(name)
        marked = name.endswith(_REMOVING_SUFFIX)
        # A marked folder of this build's id was renamed away by another build
        # while this one was not running; Nuitka unpacks this build afresh.
        if build_id is None or (build_id == current_id and not marked) or not os.path.isdir(path):
            continue
        if _is_same_folder(path, resource_root):
            continue
        if _holds_running_executable(path, executables):
            logger.info(_("Not removing {0}: a running build uses it").format(path))
            continue
        if not marked:
            # Marks the folder so a delete cut short is finished at the next
            # start; on Windows, failing here also means it is in use.
            renamed = path + _REMOVING_SUFFIX
            try:
                os.rename(path, renamed)
            except FileNotFoundError:
                continue  # another instance starting at the same time took it
            except OSError as e:
                logger.info(_("Not removing {0}, possibly in use: {1}").format(path, e))
                continue
            path = renamed
        _rmtree(path)
        if os.path.exists(path):
            logger.warning(_("Could not fully remove {0}; trying again at the next start").format(path))
        else:
            logger.info(_("Removed old build folder {0}").format(path))
            removed.append(path)
    return removed


def _rmtree(path: str) -> None:
    """``shutil.rmtree`` that also deletes read-only files, which Windows
    refuses to unlink, and otherwise leaves what it cannot delete."""
    def retry_writable(func, failed_path, _exc):
        if func not in (os.unlink, os.remove, os.rmdir):
            return
        try:
            os.chmod(failed_path, stat.S_IWRITE | stat.S_IREAD)
            func(failed_path)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry_writable)
    else:
        shutil.rmtree(path, onerror=retry_writable)
