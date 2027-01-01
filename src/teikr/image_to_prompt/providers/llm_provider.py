from __future__ import annotations

from extensions.llm import CancelToken, GenerationRequest, LLMResponseException, Message
from extensions.llm.transport import HTTPStatusError
from lib.translations import _
from teikr.image_to_prompt.base import ImageToPromptProvider
from teikr.image_to_prompt.instruction import instruction_for, strip_lead_in
from teikr.image_to_prompt.types import (
    ImageToPromptBackend,
    ImageToPromptRequest,
    ImageToPromptResult,
)
from teikr.llm.media import media_attachment
from teikr.llm.request import request_text
from teikr.llm.settings import PURPOSE_IMAGE, get_llm_client

# HTTP errors about the key, the address or the rate, not about the image.
NOT_ABOUT_THE_IMAGE = (401, 403, 404, 429)


class LLMImageDescriber:
    """Describes an image through the LLM server from the LLM settings."""

    def describe_image(
        self, image_path: str, prompt_hint: str = "", cancel: CancelToken | None = None,
    ) -> str:
        """Raises LLMResponseException when there is no usable description and
        LLMGenerationCancelled when *cancel* is set."""
        client = get_llm_client(PURPOSE_IMAGE)
        request = GenerationRequest(
            [Message.user(instruction_for(prompt_hint), media_attachment(image_path, client))])
        try:
            return strip_lead_in(request_text(client, request, cancel))
        except HTTPStatusError as e:
            if e.status in NOT_ABOUT_THE_IMAGE:
                raise
            raise LLMResponseException(_(
                "{0}\n\nThe model may not be able to read images. The LLM settings have a "
                "separate field for an image model."
            ).format(e)) from e


class LLMProvider(ImageToPromptProvider):
    """Asks the configured LLM server. ``request.extra["cancel"]`` can hold a
    CancelToken that stops the request."""

    def __init__(self, llm_impl=None):
        self._llm_impl = llm_impl or LLMImageDescriber()

    @property
    def name(self) -> str:
        return "LLM"

    def generate(self, request: ImageToPromptRequest) -> ImageToPromptResult:
        text = self._llm_impl.describe_image(
            request.image_path,
            prompt_hint=request.prompt_hint or "",
            cancel=request.extra.get("cancel"),
        )
        return ImageToPromptResult(
            backend=ImageToPromptBackend.LLM,
            positive_prompt=text,
            metadata={"provider": self.name},
        )
