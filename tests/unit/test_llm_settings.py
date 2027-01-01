"""teikr.llm: LLM settings and clients from config.json, and the stored API key."""

import json
import os
import subprocess
import sys

import pytest

import lib.encryptor as encryptor
import teikr.config as config_module
from extensions.llm import LLMUnavailable
from teikr.config import Config
from teikr.llm import api_key as api_key_module
from teikr.llm.api_key import forget_cached_api_key, get_api_key, set_api_key, stored_key_problem
from teikr.llm.settings import (
    DEFAULT_OLLAMA_MODEL,
    PURPOSE_IMAGE,
    PURPOSE_PROMPT,
    get_llm_client,
    llm_enabled,
    llm_settings_from_config,
    server_id,
)

REMOTE = dict(backend="openai_compatible", base_url="https://a.example/v1")


def config_with(**values) -> Config:
    """A Config read from a config.json whose llm_* keys are exactly *values*."""
    path = os.path.join(os.environ["TEIKR_CONFIGS_DIR"], "config.json")
    with open(path, encoding="utf-8") as f:
        data = {k: v for k, v in json.load(f).items() if not k.startswith("llm_")}
    data.update(values)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return Config()


class TestSettings:
    def test_a_config_without_llm_keys_is_off_and_names_local_ollama(self):
        c = config_with()
        assert not llm_enabled(c)
        settings = llm_settings_from_config(PURPOSE_PROMPT, c)
        assert settings.backend == "ollama"
        assert settings.resolved_base_url == "http://127.0.0.1:11434"
        assert settings.model == DEFAULT_OLLAMA_MODEL
        assert settings.timeout_seconds == 180
        assert settings.user_agent == "Teikr"

    def test_null_means_the_default(self):
        assert llm_settings_from_config(PURPOSE_PROMPT, config_with(llm_backend=None)).backend == "ollama"

    def test_the_shipped_example_holds_the_defaults(self):
        with open(Config.EXAMPLE_CONFIG_LOC, encoding="utf-8") as f:
            example = json.load(f)
        assert {k: v for k, v in example.items() if k.startswith("llm_")} == Config.LLM_DEFAULTS

    def test_every_llm_key_can_be_saved(self):
        assert set(Config.LLM_DEFAULTS) <= set(Config.DIALOG_FIELDS)

    def test_the_default_model_is_for_ollama_only(self):
        assert llm_settings_from_config(PURPOSE_PROMPT, backend="openai_compatible").model == ""

    def test_the_image_model_applies_to_images_only(self):
        c = config_with(llm_model_name="text", llm_image_model="eyes")
        assert llm_settings_from_config(PURPOSE_IMAGE, c).model == "eyes"
        assert llm_settings_from_config(PURPOSE_PROMPT, c).model == "text"
        assert llm_settings_from_config(PURPOSE_IMAGE, config_with(llm_model_name="text")).model == "text"

    @pytest.mark.parametrize("key, value", [
        ("llm_backend", "nonsense"),
        ("llm_backend", "systemone"),
        ("llm_base_url", 5),
        ("llm_model_name", 5),
        ("llm_image_model", 5),
        ("llm_timeout_seconds", "soon"),
        ("llm_supports_vision", "maybe"),
        ("llm_send_images_as_jpeg", "false"),
        ("llm_track_prompts_and_responses", "false"),
        ("llm_thinking_budget_chars", 0),
    ])
    def test_an_invalid_value_is_reported(self, key, value):
        with pytest.raises(LLMUnavailable):
            llm_settings_from_config(PURPOSE_IMAGE, config_with(**{key: value}))

    def test_the_text_false_does_not_switch_the_llm_on(self, app_config):
        app_config.llm_enabled = "false"
        assert not llm_enabled()
        with pytest.raises(LLMUnavailable):
            get_llm_client(PURPOSE_PROMPT)


class TestClient:
    def test_switched_off_gives_no_client(self):
        with pytest.raises(LLMUnavailable):
            get_llm_client(PURPOSE_PROMPT)

    def test_it_is_shared_until_the_settings_change(self, app_config):
        app_config.llm_enabled = True
        first = get_llm_client(PURPOSE_PROMPT)
        assert get_llm_client(PURPOSE_PROMPT) is first
        app_config.llm_model_name = "other"
        second = get_llm_client(PURPOSE_PROMPT)
        assert second is not first
        assert second.settings.model == "other"

    def test_each_purpose_counts_its_own_failures(self, app_config):
        app_config.llm_enabled = True
        assert get_llm_client(PURPOSE_PROMPT).state_key != get_llm_client(PURPOSE_IMAGE).state_key

    def test_a_server_on_another_machine_needs_a_model(self, app_config):
        app_config.llm_enabled = True
        app_config.llm_backend = "openai_compatible"
        app_config.llm_base_url = "https://a.example/v1"
        with pytest.raises(LLMUnavailable):
            get_llm_client(PURPOSE_PROMPT)
        app_config.llm_model_name = "m"
        assert get_llm_client(PURPOSE_PROMPT).settings.model == "m"


class TestAPIKey:
    def test_it_goes_only_to_the_server_it_was_stored_for(self):
        assert set_api_key(server_id(llm_settings_from_config(PURPOSE_PROMPT, **REMOTE)), "secret")
        forget_cached_api_key()

        def key_for(**server):
            return llm_settings_from_config(PURPOSE_PROMPT, **server).api_key

        assert key_for(**REMOTE) == "secret"
        assert key_for(backend="openai_compatible", base_url="https://b.example/v1") == ""
        assert key_for(backend="ollama", base_url="https://a.example/v1") == ""

    def test_an_empty_key_deletes_the_stored_one(self):
        assert set_api_key("server", "secret")
        assert set_api_key("server", "")
        forget_cached_api_key()
        assert get_api_key("server") == ""
        assert stored_key_problem() == ""

    def test_the_settings_do_not_show_it(self):
        assert "secret" not in repr(llm_settings_from_config(PURPOSE_PROMPT, api_key="secret"))

    def test_an_unreadable_key_stops_remote_servers_only(self, monkeypatch):
        assert set_api_key("server", "secret")
        forget_cached_api_key()
        monkeypatch.setattr(encryptor, "retrieve_encrypted_password", lambda *_args: None)
        assert get_api_key("server") == ""
        assert stored_key_problem()
        with pytest.raises(LLMUnavailable):
            llm_settings_from_config(PURPOSE_PROMPT, **REMOTE)
        assert llm_settings_from_config(PURPOSE_PROMPT).api_key == ""

    def test_a_key_that_needs_oqs_is_reported_without_decrypting(self, monkeypatch):
        assert set_api_key("server", "secret")
        forget_cached_api_key()
        decrypted = []
        monkeypatch.setattr(encryptor, "stored_keys_need_unavailable_oqs", lambda *_args: True)
        monkeypatch.setattr(encryptor, "retrieve_encrypted_password", lambda *args: decrypted.append(args))
        assert stored_key_problem()
        assert decrypted == []

    def test_no_stored_key_is_no_problem(self):
        assert api_key_module.get_api_key("server") == ""
        assert stored_key_problem() == ""


def test_the_service_module_imports_no_qt():
    code = (
        "import sys; sys.modules['PySide6'] = None\n"
        "import teikr.llm.settings\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.join(root, "src"), root])}
    result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_the_isolated_config_reaches_no_real_server():
    assert config_module.config.llm_enabled is False
    assert config_module.config.llm_base_url == "http://127.0.0.1:1"


class TestKeyFromConfigJson:
    """A key entered as llm_api_key in config.json, for use without a window."""

    SERVER = "openai_compatible https://a.example/v1"

    @pytest.fixture
    def entered(self, app_config):
        app_config.dict["llm_api_key"] = " secret "
        app_config.llm_backend = app_config.dict["llm_backend"] = "openai_compatible"
        app_config.llm_base_url = app_config.dict["llm_base_url"] = "https://a.example/v1"
        app_config.persist()
        return app_config

    @staticmethod
    def in_file(config):
        with open(config.config_path, encoding="utf-8") as f:
            return json.load(f)["llm_api_key"]

    def test_the_first_use_moves_it_to_the_store(self, entered):
        assert get_api_key(self.SERVER) == "secret"
        assert self.in_file(entered) is None
        forget_cached_api_key()
        assert get_api_key(self.SERVER) == "secret"

    def test_it_belongs_to_the_configured_server_only(self, entered):
        assert get_api_key("openai_compatible https://b.example/v1") == ""
        assert get_api_key(self.SERVER) == "secret"

    def test_it_replaces_the_stored_key(self, app_config, entered):
        entered.dict["llm_api_key"] = None
        assert set_api_key(self.SERVER, "older")
        entered.dict["llm_api_key"] = "newer"
        forget_cached_api_key()
        assert get_api_key(self.SERVER) == "newer"

    def test_one_that_cannot_be_stored_stays_and_works(self, entered, monkeypatch):
        monkeypatch.setattr(encryptor, "store_encrypted_password", lambda *_args: False)
        assert get_api_key(self.SERVER) == "secret"
        assert self.in_file(entered) == " secret "

    def test_a_key_set_in_the_window_removes_it(self, entered):
        assert set_api_key(self.SERVER, "newer")
        assert self.in_file(entered) is None
        forget_cached_api_key()
        assert get_api_key(self.SERVER) == "newer"

    def test_with_an_invalid_server_it_is_left_alone(self, entered):
        entered.llm_backend = "nonsense"
        assert get_api_key(self.SERVER) == ""
        assert self.in_file(entered) == " secret "

    def test_it_never_reaches_the_log(self, entered, monkeypatch):
        messages = []
        for level in ("info", "warning", "error"):
            monkeypatch.setattr(api_key_module.logger, level, lambda message, *args: messages.append(str(message)))
        get_api_key(self.SERVER)
        assert messages and "secret" not in "".join(messages)
