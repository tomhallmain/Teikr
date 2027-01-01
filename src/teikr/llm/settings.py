"""Builds the LLM settings and clients from config.json.

extensions.llm takes its settings as an argument; this module is the one
place that reads the llm_* config keys for it.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Dict, Tuple

from extensions.llm import LLMClient, LLMSettings, LLMUnavailable, reset_shared_state
from extensions.llm.settings import BACKEND_ANTHROPIC, BACKEND_OLLAMA, BACKEND_OPENAI_COMPATIBLE
from lib.translations import _
from teikr.app_paths import cache_dir
from teikr.llm.api_key import get_api_key, stored_key_problem
from teikr.runtime.version import APP_NAME

# The backends that answer text prompts; the package's audio backend does not.
TEXT_BACKENDS = (BACKEND_OLLAMA, BACKEND_OPENAI_COMPATIBLE, BACKEND_ANTHROPIC)

# Used with Ollama when no model is configured. Other servers need not have a
# model of this name; there a blank model means the first one listed.
DEFAULT_OLLAMA_MODEL = "qwen4"

# Each purpose has its own client and failure count.
PURPOSE_IMAGE = "image"
PURPOSE_PROMPT = "prompt"
PURPOSES = (PURPOSE_IMAGE, PURPOSE_PROMPT)

# Names the application to LLM servers, including hosted ones.
USER_AGENT = APP_NAME

_clients_lock = threading.Lock()
_clients: Dict[str, Tuple[LLMSettings, LLMClient]] = {}


def _config(config_obj):
    if config_obj is None:
        from teikr.config import config as config_obj
    return config_obj


def _require_bool(c, key: str) -> bool:
    """bool("false") is True, so any other type is refused."""
    value = getattr(c, key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be true or false, not {value!r}")
    return value


def _invalid(error: Exception) -> LLMUnavailable:
    return LLMUnavailable(_("The LLM configuration is invalid: {0}").format(error))


def llm_enabled(config_obj=None) -> bool:
    """Whether the LLM is switched on. An invalid value counts as off."""
    return _config(config_obj).llm_enabled is True


def server_id(settings: LLMSettings) -> str:
    """Identifies the server an API key belongs to."""
    return f"{settings.backend} {settings.resolved_base_url}"


def llm_settings_from_config(purpose: str, config_obj=None, **overrides) -> LLMSettings:
    """Settings for *purpose*. *overrides* replace single LLMSettings fields.
    The API key follows from the resulting server unless it is overridden too.

    Raises LLMUnavailable for invalid values, and for a server on another
    machine while the stored API key cannot be read."""
    if purpose not in PURPOSES:
        raise ValueError(f"Unknown LLM purpose: {purpose!r}")
    c = _config(config_obj)
    try:
        values = dict(
            backend=c.llm_backend,
            base_url=c.llm_base_url or None,
            model=(purpose == PURPOSE_IMAGE and c.llm_image_model.strip()) or c.llm_model_name,
            timeout_seconds=c.llm_timeout_seconds,
            thinking_model=c.llm_thinking_model,
            supports_vision=c.llm_supports_vision,
            image_max_dim=c.llm_image_max_dim,
            send_images_as_jpeg=_require_bool(c, "llm_send_images_as_jpeg"),
            max_concurrent_requests=c.llm_max_concurrent_requests,
            # Without streaming a cancelled request would run to its end, and
            # the thinking budget only applies to a checked stream.
            use_streaming=True,
            stream_redundancy=True,
            thinking_budget_chars=c.llm_thinking_budget_chars,
            context_length=c.llm_context_length,
            keep_alive=c.llm_keep_alive,
            daily_request_limit=c.llm_daily_request_limit,
            track_prompts_and_responses=_require_bool(c, "llm_track_prompts_and_responses"),
            history_dir=cache_dir(),
            state_key=purpose,
            user_agent=USER_AGENT,
        )
        values.update(overrides)
        settings = LLMSettings(**values)
        if settings.backend not in TEXT_BACKENDS:
            raise ValueError(f"Backend {settings.backend!r} does not answer text prompts")
        if settings.thinking_budget_chars is not None and settings.thinking_budget_chars <= 0:
            raise ValueError("llm_thinking_budget_chars must be positive")
        # Parses the address, which an unusable type or form fails here.
        settings.is_remote
    except (AttributeError, TypeError, ValueError) as e:
        raise _invalid(e) from e
    if settings.backend == BACKEND_OLLAMA and not settings.model:
        settings = replace(settings, model=DEFAULT_OLLAMA_MODEL)
    if "api_key" not in overrides:
        api_key = get_api_key(server_id(settings))
        if not api_key and settings.is_remote and stored_key_problem():
            raise LLMUnavailable(stored_key_problem())
        settings = replace(settings, api_key=api_key)
    return settings


def get_llm_client(purpose: str) -> LLMClient:
    """The shared client for *purpose*, rebuilt when its settings change. Ask
    for it for every request and do not keep it.

    Raises LLMUnavailable when the LLM is switched off or misconfigured."""
    c = _config(None)
    try:
        enabled = _require_bool(c, "llm_enabled")
    except ValueError as e:
        raise _invalid(e) from e
    if not enabled:
        raise LLMUnavailable(_("The LLM is switched off in the LLM settings"))
    settings = llm_settings_from_config(purpose)
    if settings.is_remote and not settings.model:
        raise LLMUnavailable(_("A server on another machine needs a model name; enter one in the LLM settings"))
    with _clients_lock:
        cached = _clients.get(purpose)
        if cached is not None:
            if cached[0] == settings:
                return cached[1]
            # Failure counts and health belong to the old server or model.
            reset_shared_state()
        client = LLMClient(settings)
        _clients[purpose] = (settings, client)
        return client


def clear_llm_client() -> None:
    """Forget the shared clients and the failure counts and health they gathered."""
    with _clients_lock:
        _clients.clear()
    reset_shared_state()
