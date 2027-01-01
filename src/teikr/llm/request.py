"""One request to the LLM and the check that its answer can be used."""

from __future__ import annotations

import time

from extensions.llm import (
    PRIORITY_INTERACTIVE,
    CancelToken,
    GenerationRequest,
    GenerationResult,
    LLMClient,
    LLMResponseException,
)
from extensions.llm.refusal import reply_kind
from lib.logging_setup import get_logger
from lib.translations import _
from teikr.config import config

logger = get_logger("llm.request")

# Finish reasons of an answer the provider withheld or broke off.
REFUSAL_FINISH_REASONS = ("refusal", "content_filter")


def request_text(
    client: LLMClient,
    request: GenerationRequest,
    cancel: CancelToken | None = None,
    priority: int = PRIORITY_INTERACTIVE,
) -> str:
    """The answer to *request*, without reasoning. Raises LLMResponseException
    when there is none to use: declined, cut off or empty."""
    started = time.monotonic()
    result = client.generate(request, cancel=cancel, priority=priority)
    logger.info(_("LLM request ({0}): model {1}, {2:.1f} s, finish reason {3}").format(
        client.state_key, result.model, time.monotonic() - started,
        result.truncation_reason or result.finish_reason))
    if config.debug:
        sent = "\n".join(message.text for message in request.messages)
        logger.debug(f"LLM request text: {sent}\nLLM answer: {result.raw_text}")
    return usable_text(result)


def usable_text(result: GenerationResult) -> str:
    text = result.text.strip()
    if result.finish_reason in REFUSAL_FINISH_REASONS or reply_kind(text):
        raise LLMResponseException(_("The model declined: {0}").format(text or result.finish_reason))
    if result.truncated:
        raise LLMResponseException(_(
            "The model's answer was cut off ({0}). Try again, or raise the limits in the LLM settings."
        ).format(result.truncation_reason))
    if not text:
        raise LLMResponseException(_(
            "The model gave no answer. A model that reasons first may need a longer "
            "timeout or a larger thinking budget."
        ))
    return text
