"""The cloud backends' API keys: moved from config.json into the encrypted
store, and read from there. The credential store is the in-memory fake."""

import importlib
import json

import pytest

import lib.encryptor as encryptor
from teikr.generators import cloud_api_key as module
from teikr.generators.bfl import BFLGen
from teikr.generators.cloud_api_key import (
    CLOUD_BACKENDS,
    forget_cached_cloud_api_keys,
    get_cloud_api_key,
    require_cloud_api_key,
    set_cloud_api_key,
)
from teikr.generators.cloud_base import CloudGenBase


@pytest.fixture
def section(app_config):
    """The cloud_backends section, as loaded from config.json."""
    values = {"save_path": "out", "bfl_api_key": "bfl-secret", "fal_api_key": " fal-secret ", "grok_api_key": None}
    app_config.dict["cloud_backends"] = app_config.cloud_backends = values
    app_config.persist()
    return values


def file_text(app_config):
    with open(app_config.config_path, encoding="utf-8") as f:
        return f.read()


def enter(app_config, name, value):
    """What a restart after an edit of config.json amounts to."""
    app_config.cloud_backends[name] = value
    app_config.persist()
    forget_cached_cloud_api_keys()


def test_the_first_request_moves_every_key(app_config, section):
    assert require_cloud_api_key("bfl") == "bfl-secret"
    assert "secret" not in file_text(app_config)
    assert json.loads(file_text(app_config))["cloud_backends"] == {
        "save_path": "out", "bfl_api_key": None, "fal_api_key": None, "grok_api_key": None}

    forget_cached_cloud_api_keys()
    assert require_cloud_api_key("bfl") == "bfl-secret"
    assert require_cloud_api_key("fal") == "fal-secret"


def test_the_generators_use_it(section):
    assert BFLGen()._api_key() == "bfl-secret"


@pytest.mark.parametrize("name, shown", [("grok", "Grok"), ("stability_ai", "Stability AI")])
def test_a_missing_key_is_reported_by_name(section, name, shown):
    with pytest.raises(ValueError, match=shown):
        require_cloud_api_key(name)


def test_a_key_entered_again_replaces_the_stored_one(app_config, section):
    require_cloud_api_key("bfl")
    enter(app_config, "bfl_api_key", "newer")
    assert require_cloud_api_key("bfl") == "newer"
    assert "newer" not in file_text(app_config)


def test_an_empty_text_in_the_file_keeps_the_stored_key(app_config, section):
    require_cloud_api_key("bfl")
    enter(app_config, "bfl_api_key", "")
    assert require_cloud_api_key("bfl") == "bfl-secret"


def test_a_key_can_be_set_and_deleted(app_config, section):
    # Before the first request, so the old key is still in the file.
    assert set_cloud_api_key("bfl", " newer ")
    assert "bfl-secret" not in file_text(app_config)
    forget_cached_cloud_api_keys()
    assert get_cloud_api_key("bfl") == "newer"

    assert set_cloud_api_key("bfl", "")
    forget_cached_cloud_api_keys()
    assert get_cloud_api_key("bfl") == ""
    assert get_cloud_api_key("fal") == "fal-secret"


def test_every_cloud_backend_is_listed():
    for name in ("bfl", "fal_ai", "google_imagen", "grok", "huggingface", "ideogram", "openai_gen", "replicate",
                 "stability_ai"):
        importlib.import_module(f"teikr.generators.{name}")
    found = {}
    pending = [CloudGenBase]
    while pending:
        for cls in pending.pop().__subclasses__():
            pending.append(cls)
            if cls.__module__.startswith("teikr.") and cls.BACKEND_NAME:
                found[cls.BACKEND_NAME] = cls.DISPLAY_NAME
    assert found == CLOUD_BACKENDS


@pytest.mark.parametrize("stored, read_back", [(False, None), (True, None), (True, "something else")])
def test_a_key_that_cannot_be_stored_stays_and_works(app_config, section, monkeypatch, stored, read_back):
    attempts = []
    monkeypatch.setattr(encryptor, "store_encrypted_password", lambda *args: attempts.append(args) or stored)
    monkeypatch.setattr(encryptor, "retrieve_encrypted_password", lambda *_args: read_back)
    monkeypatch.setattr(encryptor.PasswordManager, "retrieve_password", staticmethod(lambda *_args: b"entry"))
    assert require_cloud_api_key("bfl") == "bfl-secret"
    assert require_cloud_api_key("bfl") == "bfl-secret"
    assert "bfl-secret" in file_text(app_config)
    assert len(attempts) == 2  # one per key, not one per request


def test_a_key_that_stays_in_the_file_still_works(app_config, section, monkeypatch):
    def fail():
        raise OSError("read-only")

    monkeypatch.setattr(app_config, "persist", fail)
    assert require_cloud_api_key("bfl") == "bfl-secret"


def test_an_unreadable_key_is_not_reported_as_missing(app_config, section, monkeypatch):
    require_cloud_api_key("bfl")
    forget_cached_cloud_api_keys()
    monkeypatch.setattr(encryptor, "stored_keys_need_unavailable_oqs", lambda *_args: True)
    with pytest.raises(ValueError, match="OQS"):
        require_cloud_api_key("bfl")


def test_no_key_reaches_the_log(section, monkeypatch):
    messages = []
    for level in ("info", "warning", "error"):
        monkeypatch.setattr(module.logger, level, lambda message, *args: messages.append(str(message)))
    require_cloud_api_key("bfl")
    assert messages and "secret" not in "".join(messages)
