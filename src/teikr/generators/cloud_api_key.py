"""The cloud backends' API keys, kept in the encrypted password store.

Keys are entered in the Config window. Those found in config.json, as
``<backend>_api_key`` in the ``cloud_backends`` section, are moved into the
store on first use and set to null in the file.
"""

from __future__ import annotations

import threading

from lib.logging_setup import get_logger
from lib.translations import _
from teikr.config import config
from teikr.globals import Globals
from teikr.persistence.key_identity import key_identifier

logger = get_logger("generators.cloud_api_key")

_KEY_SUFFIX = "_api_key"

#: Backend names, as in the generators' BACKEND_NAME, and their display names.
CLOUD_BACKENDS = {
    "stability_ai": "Stability AI",
    "bfl": "BFL Flux",
    "fal": "Fal.ai",
    "huggingface": "HuggingFace",
    "replicate": "Replicate",
    "openai": "OpenAI",
    "grok": "Grok",
    "google": "Google Imagen",
    "ideogram": "Ideogram",
}

_lock = threading.Lock()
# Keys by their name in config.json, "" for none. Decrypting is slow and every
# request asks for a key.
_cached: dict[str, str] = {}
# Changes that failed, which every request would otherwise try and log again.
_failed: set[tuple[str, str]] = set()


def require_cloud_api_key(backend_name: str) -> str:
    """The API key of *backend_name* (``"bfl"`` for ``bfl_api_key``). Raises
    ValueError if there is none or the stored one cannot be read."""
    key = get_cloud_api_key(backend_name)
    if not key:
        raise ValueError(_("There is no API key for {0}. Enter it in the Config window.").format(
            CLOUD_BACKENDS.get(backend_name, backend_name)))
    return key


def get_cloud_api_key(backend_name: str) -> str:
    """As require_cloud_api_key, but empty if there is none."""
    name = backend_name + _KEY_SUFFIX
    with _lock:
        _move_keys_from_config()
        # Still in config.json if it could not be stored.
        key = str(config.cloud_backends.get(name) or "").strip()
        if key:
            return key
        if name not in _cached:
            _cached[name] = _read(name)
        return _cached[name]


def set_cloud_api_key(backend_name: str, key: str) -> bool:
    """Store *key*, replacing any stored one; an empty *key* deletes it. False
    if that failed."""
    name = backend_name + _KEY_SUFFIX
    key = key.strip()
    with _lock:
        if not _try_write(name, key):
            return False
        if config.cloud_backends.get(name):
            # Left there, it would replace the stored key at the next start.
            return _clear_in_config([name])
        return True


def forget_cached_cloud_api_keys() -> None:
    """Read the store again on the next request."""
    with _lock:
        _cached.clear()
        _failed.clear()


def _password_id(name: str) -> str:
    return f"cloud_{name}"


def _read(name: str) -> str:
    from lib.encryptor import (
        PasswordManager, retrieve_encrypted_password, stored_keys_need_unavailable_oqs,
    )

    service, identifier = Globals.SERVICE_NAME, key_identifier()
    # retrieve_encrypted_password returns None for a failure as well as for no
    # entry, so whether there is an entry is asked first.
    if PasswordManager.retrieve_password(service, identifier, _password_id(name)) is None:
        return ""
    if stored_keys_need_unavailable_oqs(service, identifier):
        raise ValueError(_(
            "The stored API key '{0}' needs OQS, which this version of the application lacks"
        ).format(name))
    key = retrieve_encrypted_password(service, identifier, _password_id(name))
    if not key:
        raise ValueError(_(
            "The stored API key '{0}' is unreadable; enter it again in the Config window"
        ).format(name))
    return key


def _write(name: str, key: str) -> bool:
    """Store *key*, or delete the stored one if it is empty. True only once a
    stored key has been read back, since its copy in config.json goes then."""
    from lib.encryptor import PasswordManager, delete_stored_password, store_encrypted_password

    service, identifier, password_id = Globals.SERVICE_NAME, key_identifier(), _password_id(name)
    if key:
        return store_encrypted_password(service, identifier, password_id, key) and _read(name) == key
    if PasswordManager.retrieve_password(service, identifier, password_id) is not None:
        delete_stored_password(service, identifier, password_id)
    return True


def _try_write(name: str, key: str) -> bool:
    try:
        done, reason = _write(name, key), ""
    except Exception as e:
        done, reason = False, str(e)
    if done:
        _cached[name] = key
    else:
        logger.error(_("Could not update '{0}' in encrypted storage. {1}").format(name, reason))
    return done


def _clear_in_config(names: list[str]) -> bool:
    for name in names:
        config.cloud_backends[name] = None
    try:
        config.persist()
    except Exception as e:
        logger.warning(_("API keys are in encrypted storage but could not be removed from config.json ({0}): {1}").format(
            ", ".join(names), e))
        return False
    return True


def _move_keys_from_config() -> None:
    """Called with _lock held."""
    moved = []
    for name, value in config.cloud_backends.items():
        key = str(value or "").strip()
        if not name.endswith(_KEY_SUFFIX) or not key or (name, key) in _failed:
            continue
        if _try_write(name, key):
            moved.append(name)
        else:
            _failed.add((name, key))
    if moved and _clear_in_config(moved):
        logger.info(_("Moved API keys from config.json to encrypted storage: {0}").format(", ".join(moved)))
