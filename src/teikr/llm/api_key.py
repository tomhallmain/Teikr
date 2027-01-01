"""The LLM server's API key, kept in the encrypted password store.

The key is stored together with the server it was entered for and handed out
for that server only, so editing the server address, in the settings dialog or
in config.json, never sends one server's key to another.
"""

from __future__ import annotations

import json
import threading
from typing import NamedTuple, Optional

from lib.logging_setup import get_logger
from lib.translations import _
from teikr.globals import Globals
from teikr.persistence.key_identity import key_identifier

logger = get_logger("llm.api_key")

_PASSWORD_ID = "llm_api_key"


class _Stored(NamedTuple):
    server: str = ""
    key: str = ""
    #: Why a stored key cannot be used; empty if it can, or if there is none.
    problem: str = ""


_lock = threading.Lock()
# None before the first read. Decrypting is slow and every request asks for
# the key.
_cached: Optional[_Stored] = None


def _read_store() -> _Stored:
    from lib.encryptor import (
        PasswordManager, retrieve_encrypted_password, stored_keys_need_unavailable_oqs,
    )

    service, identifier = Globals.SERVICE_NAME, key_identifier()
    # retrieve_encrypted_password returns None for a failure as well as for no
    # entry, so whether there is an entry is asked first.
    try:
        if PasswordManager.retrieve_password(service, identifier, _PASSWORD_ID) is None:
            return _Stored()
        needs_oqs = stored_keys_need_unavailable_oqs(service, identifier)
    except Exception as e:
        problem = _("The stored LLM API key could not be read: {0}").format(e)
        logger.error(problem)
        return _Stored(problem=problem)
    if needs_oqs:
        problem = _("The stored LLM API key needs OQS, which this version of the application lacks")
        logger.error(problem)
        return _Stored(problem=problem)
    stored = retrieve_encrypted_password(service, identifier, _PASSWORD_ID)
    try:
        data = json.loads(stored)
        return _Stored(str(data["server"]), str(data["key"]))
    except (ValueError, KeyError, TypeError):
        problem = _("The stored LLM API key is unreadable; enter it again in the LLM settings")
        logger.error(problem)
        return _Stored(problem=problem)


def _stored() -> _Stored:
    global _cached
    with _lock:
        if _cached is None:
            _cached = _read_store()
        return _cached


def get_api_key(server: str) -> str:
    """The key stored for *server*; empty if there is none, it belongs to
    another server, or it cannot be read (see ``stored_key_problem``)."""
    stored = _stored()
    return stored.key if stored.server == server else ""


def stored_key_problem() -> str:
    """Why the stored key cannot be read; empty if it can or there is none."""
    return _stored().problem


def set_api_key(server: str, key: str) -> bool:
    """Store *key* for *server*, replacing any stored key; an empty *key*
    deletes it. False if the store could not be written."""
    global _cached
    from lib.encryptor import delete_stored_password, store_encrypted_password

    key = key.strip()
    with _lock:
        try:
            service, identifier = Globals.SERVICE_NAME, key_identifier()
            if key:
                value = json.dumps({"server": server, "key": key})
                if not store_encrypted_password(service, identifier, _PASSWORD_ID, value):
                    return False
            elif (_cached or _read_store()) != _Stored():
                delete_stored_password(service, identifier, _PASSWORD_ID)
        except Exception as e:
            logger.error(_("Could not update the stored LLM API key: {0}").format(e))
            return False
        _cached = _Stored(server, key) if key else _Stored()
        return True


def forget_cached_api_key() -> None:
    """Read the store again on the next request."""
    global _cached
    with _lock:
        _cached = None
