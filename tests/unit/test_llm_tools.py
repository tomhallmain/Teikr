"""The LLM functions behind the MCP tools. No server is contacted."""

from types import SimpleNamespace

import pytest

import teikr.runs.llm_tools as tools_module
from extensions.llm import LLMGenerationCancelled, LLMUnavailable
from lib.translations import _
from teikr.globals import SoftwareType
from teikr.prompts.blacklist import BlacklistException
from teikr.runs.llm_tools import REMOTE_IMAGES_KEY, LLMTools


@pytest.fixture
def tools():
    return LLMTools(lambda: (SoftwareType.ComfyUI.name, "", False))


@pytest.fixture
def improver(monkeypatch):
    """A scripted improve_prompt: records its calls, answers or raises ``answer``."""
    state = SimpleNamespace(calls=[], answer="better")

    def improve(prompt, **kwargs):
        state.calls.append((prompt, kwargs))
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    monkeypatch.setattr(tools_module, "improve_prompt", improve)
    monkeypatch.setattr(tools_module.Model, "load_all_if_unloaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(tools_module.Model, "get_models", lambda *args, **kwargs: [])
    return state


@pytest.fixture
def describer(monkeypatch):
    """A scripted image description for a server that is remote or not."""
    state = SimpleNamespace(calls=[], remote=False, answer="a red car")

    def describe(self, image_path, prompt_hint="", cancel=None):
        state.calls.append((image_path, prompt_hint))
        return state.answer

    monkeypatch.setattr(tools_module.LLMImageDescriber, "describe_image", describe)
    monkeypatch.setattr(
        tools_module, "get_llm_client",
        lambda purpose: SimpleNamespace(settings=SimpleNamespace(is_remote=state.remote)))
    monkeypatch.setattr(
        tools_module.Prompter, "filter_taken_prompt", staticmethod(lambda positive, negative: (positive, negative)))
    return state


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"image")
    return str(path)


class TestImprovePrompt:
    def test_the_answer_and_what_is_asked(self, tools, improver):
        assert tools.improve_prompt("a Cat, (fog:1.2)", "more mood") == {"prompt": "better"}
        prompt, kwargs = improver.calls[0]
        assert (prompt, kwargs["wish"]) == ("a Cat, (fog:1.2)", "more mood")
        assert kwargs["user_tags"] == {"a cat", "fog"}
        assert kwargs["long_prompts"] is False

    def test_cloud_models_read_long_prompts(self, improver):
        cloud = next(software for software in SoftwareType if software.is_cloud())
        LLMTools(lambda: (cloud.name, "", False)).improve_prompt("a cat")
        assert improver.calls[0][1]["long_prompts"] is True

    def test_an_empty_prompt_is_not_sent(self, tools, improver):
        assert tools.improve_prompt("  ")["error"] == "invalid arguments"
        assert improver.calls == []

    @pytest.mark.parametrize("error", [LLMUnavailable("switched off"), RuntimeError("switched off")])
    def test_a_failure_is_an_error_with_its_reason(self, tools, improver, error):
        improver.answer = error
        assert tools.improve_prompt("a cat") == {"error": "llm failed", "data": "switched off"}


class TestDescribeImage:
    def test_the_description_and_what_is_asked(self, tools, describer, image):
        assert tools.describe_image(image, "the sky") == {"prompt": "a red car"}
        assert describer.calls == [(image, "the sky")]

    def test_a_remote_server_needs_permission(self, tools, describer, image, app_config, monkeypatch):
        describer.remote = True
        monkeypatch.setattr(app_config, REMOTE_IMAGES_KEY, False)
        assert REMOTE_IMAGES_KEY in tools.describe_image(image)["data"]
        assert describer.calls == []
        monkeypatch.setattr(app_config, REMOTE_IMAGES_KEY, True)
        assert tools.describe_image(image) == {"prompt": "a red car"}

    def test_a_text_is_no_permission(self, tools, describer, image, app_config, monkeypatch):
        describer.remote = True
        monkeypatch.setattr(app_config, REMOTE_IMAGES_KEY, "false")
        assert tools.describe_image(image)["error"] == "llm failed"

    @pytest.mark.parametrize("path", ["", "a.png", r"\\host\share\a.png", "//host/share/a.png"])
    def test_only_a_full_local_path_is_taken(self, tools, describer, path):
        assert tools.describe_image(path)["error"] == "llm failed"
        assert describer.calls == []

    def test_a_folder_is_refused(self, tools, describer, tmp_path):
        assert tools.describe_image(str(tmp_path))["error"] == "llm failed"

    def test_the_blacklist_applies(self, tools, describer, image, monkeypatch):
        def block(positive, negative):
            raise BlacklistException("blocked", [], {})

        monkeypatch.setattr(tools_module.Prompter, "filter_taken_prompt", staticmethod(block))
        assert tools.describe_image(image) == {"error": "llm failed", "data": "blocked"}

    def test_a_description_blocked_entirely_is_an_error(self, tools, describer, image, monkeypatch):
        monkeypatch.setattr(
            tools_module.Prompter, "filter_taken_prompt", staticmethod(lambda positive, negative: ("", negative)))
        assert tools.describe_image(image)["data"] == _("The blacklist blocked the whole description")


class TestClosing:
    def test_it_cancels_the_request_in_progress(self, tools, monkeypatch):
        def improve(prompt, cancel, **kwargs):
            tools.close()
            assert cancel.is_cancelled
            raise LLMGenerationCancelled()

        monkeypatch.setattr(tools_module, "improve_prompt", improve)
        monkeypatch.setattr(tools, "_takes_long_prompts", lambda: False)
        assert tools.improve_prompt("a cat")["error"] == "cancelled"

    def test_later_requests_are_refused(self, tools, improver):
        tools.close()
        assert tools.improve_prompt("a cat")["error"] == "cancelled"
        assert improver.calls == []
