"""The LLM functions offered to MCP clients: improving a prompt and describing
an image, without a run."""

from __future__ import annotations

import os
import threading
from typing import Callable

from extensions.llm import CancelToken, LLMGenerationCancelled, LLMResponseException, LLMUnavailable
from lib.logging_setup import get_logger
from lib.translations import _
from teikr.config import config
from teikr.globals import SoftwareType
from teikr.image_to_prompt.providers.llm_provider import LLMImageDescriber
from teikr.llm.settings import PURPOSE_IMAGE, get_llm_client
from teikr.models.model import Model
from teikr.prompts.blacklist import BlacklistException, normalize_user_tag
from teikr.prompts.prompt_improver import improve_prompt
from teikr.prompts.prompter import Prompter

logger = get_logger("runs.llm_tools")

REMOTE_IMAGES_KEY = "llm_mcp_send_images_to_remote"


class LLMTools:
    """Each call blocks until the LLM has answered, so it must not run on the
    GUI thread. The reply is ``{"prompt": ...}`` or has an ``error`` and the
    reason as ``data``.

    *model_selection* returns the chosen software type, model tags and
    inpainting switch, callable from any thread."""

    def __init__(self, model_selection: Callable[[], tuple[str, str, bool]]):
        self._model_selection = model_selection
        self._lock = threading.Lock()
        self._active: set[CancelToken] = set()
        self._closed = False

    def improve_prompt(self, prompt: str, wish: str = "") -> dict:
        if not prompt.strip():
            return {"error": "invalid arguments", "data": _("There is no prompt to improve")}
        user_tags = frozenset(filter(None, (normalize_user_tag(tag) for tag in prompt.split(","))))
        return self._answer(lambda cancel: improve_prompt(
            prompt, wish=wish, long_prompts=self._takes_long_prompts(), user_tags=user_tags, cancel=cancel))

    def describe_image(self, image_path: str, hint: str = "") -> dict:
        return self._answer(lambda cancel: self._describe(image_path, hint, cancel))

    def close(self) -> None:
        """Cancel the requests in progress and refuse further ones. A request
        left running would hold up the end of the process."""
        with self._lock:
            self._closed = True
            active = list(self._active)
        for cancel in active:
            cancel.cancel()

    def _answer(self, request: Callable[[CancelToken], str]) -> dict:
        cancel = CancelToken()
        closing = {"error": "cancelled", "data": _("The application is closing")}
        with self._lock:
            if self._closed:
                return closing
            self._active.add(cancel)
        try:
            return {"prompt": request(cancel)}
        except LLMGenerationCancelled:
            return closing
        except (LLMResponseException, BlacklistException) as e:
            logger.warning(_("An LLM request of an MCP client failed: {0}").format(e))
            return {"error": "llm failed", "data": str(e)}
        except Exception as e:
            logger.exception(_("An LLM request of an MCP client failed: {0}").format(e))
            return {"error": "llm failed", "data": str(e)}
        finally:
            with self._lock:
                self._active.discard(cancel)

    def _describe(self, image_path: str, hint: str, cancel: CancelToken) -> str:
        # Any program on this machine can call the MCP server, so sending
        # files elsewhere needs the user's permission.
        if get_llm_client(PURPOSE_IMAGE).settings.is_remote and getattr(config, REMOTE_IMAGES_KEY) is not True:
            raise LLMUnavailable(_(
                "The LLM server is on another machine, and sending it images for MCP clients is "
                "not allowed. Set {0} to true in config.json to allow it."
            ).format(REMOTE_IMAGES_KEY))
        path = image_path.strip()
        # Opening a network path can send the user's Windows credentials to
        # the machine it names.
        if path.startswith(("\\\\", "//")) or not os.path.isabs(path) or not os.path.isfile(path):
            raise LLMUnavailable(_("Not the full path of a file on this machine: {0}").format(path))
        description = LLMImageDescriber().describe_image(path, prompt_hint=hint, cancel=cancel)
        allowed, _negative = Prompter.filter_taken_prompt(description, "")
        if not allowed.strip():
            raise LLMResponseException(_("The blacklist blocked the whole description"))
        return allowed

    def _takes_long_prompts(self) -> bool:
        """Whether every chosen model reads long prompts; cloud models do."""
        software_type, model_tags, inpainting = self._model_selection()
        try:
            if SoftwareType[software_type].is_cloud():
                return True
            Model.load_all_if_unloaded()
            models = Model.get_models(model_tags, default_tag="", inpainting=inpainting)
            return bool(models) and all(model.get_architecture_type().takes_long_prompts() for model in models)
        except Exception as e:
            logger.debug(f"Could not determine the models' architecture: {e}")
            return False
