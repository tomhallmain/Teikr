"""The LLM image-to-prompt backend: what is sent for an image, and which
answers are used. Responses are canned; no server is contacted."""

import base64
import io
import json

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import teikr.image_to_prompt.providers.llm_provider as provider_module
from extensions.llm import (
    CancelToken,
    LLMClient,
    LLMGenerationCancelled,
    LLMResponseException,
    LLMSettings,
    LLMUnavailable,
)
from teikr.image_to_prompt import ImageToPromptBackend, ImageToPromptService
from teikr.image_to_prompt.instruction import DEFAULT_INSTRUCTION
from tests.unit.llm.fakes import FakeBackend, FakeOpener, FakeResponse, chat_chunk, http_error, sse_response, text_script

LOCAL = dict(use_streaming=True, backend="ollama", model="eyes")
REMOTE = dict(use_streaming=True, backend="openai_compatible", base_url="https://llm.example/v1", model="eyes")


@pytest.fixture
def image_path(tmp_path):
    """A generated image: its prompt is in a text chunk, a camera in its EXIF."""
    info = PngInfo()
    info.add_text("parameters", "secret prompt")
    exif = Image.Exif()
    exif[0x010F] = "secret camera"
    path = tmp_path / "private_name.png"
    Image.new("RGB", (40, 20), "red").save(path, pnginfo=info, exif=exif)
    return str(path)


@pytest.fixture
def use_client(monkeypatch):
    def use(client):
        monkeypatch.setattr(provider_module, "get_llm_client", lambda purpose: client)
        return client
    return use


@pytest.fixture
def answer(use_client):
    """Has the next request answered by a fake backend with the given events."""
    def script(*texts, finish_reason="stop"):
        backend = FakeBackend(text_script(*texts, finish_reason=finish_reason))
        use_client(LLMClient(LLMSettings(**LOCAL), backend))
        return backend
    return script


def describe(image_path, **kwargs):
    service = ImageToPromptService.from_backend(ImageToPromptBackend.LLM)
    return service.generate(image_path=image_path, **kwargs)


def ollama_response(text):
    return FakeResponse("".join(json.dumps(line) + "\n" for line in (
        {"message": {"content": text}, "done": False},
        {"message": {"content": ""}, "done": True, "done_reason": "stop"},
    )))


class TestWhatIsSent:
    def test_a_local_ollama_server_gets_the_file(self, image_path, use_client):
        opener = FakeOpener(ollama_response("a red square"))
        use_client(LLMClient(LLMSettings(**LOCAL), opener=opener))
        result = describe(image_path, prompt_hint="the colours")

        assert result.backend is ImageToPromptBackend.LLM
        assert result.positive_prompt == "a red square"
        [message] = opener.payload()["messages"]
        assert message["content"] == f"{DEFAULT_INSTRUCTION} the colours"
        with open(image_path, "rb") as f:
            assert base64.b64decode(message["images"][0]) == f.read()
        assert "private_name" not in json.dumps(opener.payload())

    def test_a_remote_server_gets_no_metadata(self, image_path, use_client):
        opener = FakeOpener(sse_response(chat_chunk("a red square", finish_reason="stop")))
        use_client(LLMClient(LLMSettings(**REMOTE), opener=opener))
        describe(image_path)

        [message] = opener.payload()["messages"]
        [url] = [part["image_url"]["url"] for part in message["content"] if part["type"] == "image_url"]
        header, _comma, data = url.partition(",")
        assert header.startswith("data:image/")
        sent = base64.b64decode(data)
        assert Image.open(io.BytesIO(sent)).size == (40, 20)
        assert b"secret" not in sent
        assert "private_name" not in json.dumps(opener.payload())

    def test_an_unreadable_image_is_not_sent(self, tmp_path, answer):
        path = tmp_path / "broken.png"
        path.write_bytes(b"not an image")
        backend = answer("a red square")
        with pytest.raises(LLMUnavailable):
            describe(str(path))
        assert backend.calls == []

    def test_nothing_is_sent_while_the_llm_is_off(self, image_path):
        with pytest.raises(LLMUnavailable):
            describe(image_path)


class TestAnswers:
    def test_a_lead_in_is_dropped(self, image_path, answer):
        answer("The image shows a red square")
        assert describe(image_path).positive_prompt == "a red square"

    @pytest.mark.parametrize("text, finish_reason", [
        ("a red squ", "length"),
        ("", "stop"),
        ("<think>hm</think>", "stop"),
        ("", "refusal"),
        ("", "content_filter"),
        ("I'm sorry, I can't help with that.", "stop"),
    ])
    def test_an_unusable_answer_is_an_error(self, image_path, answer, text, finish_reason):
        answer(text, finish_reason=finish_reason)
        with pytest.raises(LLMResponseException):
            describe(image_path)

    @pytest.mark.parametrize("status, explained", [(400, True), (401, False)])
    def test_a_rejected_image_points_to_the_image_model(self, image_path, use_client, status, explained):
        url = "https://llm.example/v1/chat/completions"
        # The backend can repeat a 400 without its optional fields.
        opener = FakeOpener(*[http_error(url, status, "no images here") for _attempt in range(10)])
        use_client(LLMClient(LLMSettings(**REMOTE), opener=opener))
        with pytest.raises(LLMResponseException) as excinfo:
            describe(image_path)
        assert "no images here" in str(excinfo.value)
        assert (type(excinfo.value) is LLMResponseException) == explained


def test_a_cancelled_request_ends_as_cancelled(image_path, answer):
    answer("a red square")
    cancel = CancelToken()
    cancel.cancel()
    with pytest.raises(LLMGenerationCancelled):
        describe(image_path, extra={"cancel": cancel})
