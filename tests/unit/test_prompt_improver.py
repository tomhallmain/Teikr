"""Improving a prompt with the LLM: what stays as written, what is sent, and
which answers are used. Answers are scripted; no server is contacted."""

import pytest

import teikr.prompts.prompt_improver as improver
from extensions.llm import PRIORITY_BACKGROUND, PRIORITY_INTERACTIVE, LLMClient, LLMResponseException, LLMSettings, LLMUnavailable
from teikr.globals import BlacklistMode, PromptMode
from teikr.prompts.blacklist import Blacklist, BlacklistItem
from teikr.prompts.prompt_improver import clean_answer, improve_prompt, marks_intact, protect, restore
from teikr.prompts.prompter import Prompter
from tests.unit.llm.fakes import FakeBackend, text_script

LOCAL = dict(backend="ollama", model="m")
REMOTE = dict(backend="openai_compatible", base_url="https://llm.example/v1", model="m")


@pytest.fixture(autouse=True)
def one_item_blacklist():
    Blacklist.set_blacklist([BlacklistItem("zzqx")])


@pytest.fixture
def answers(monkeypatch):
    """Scripts the answers, one per request, and returns the backend."""
    def script(*texts, settings=LOCAL, finish_reason="stop"):
        backend = FakeBackend(*[text_script(text, finish_reason=finish_reason) for text in texts])
        client = LLMClient(LLMSettings(**settings), backend)
        monkeypatch.setattr(improver, "get_llm_client", lambda purpose: client)
        return backend
    return script


def sent_text(backend, index=0):
    return "\n".join(message.text for message in backend.calls[index]["req"].messages)


class TestProtect:
    @pytest.mark.parametrize("part", [
        "$name", "$$name", "{Name}", "${Name}",
        "[[red,blue]]", "[[~red,blue]]", "[[[dark,light] red,blue:2]]", "⟦~0⟧",
        "@@colors.txt", "@@/some/dir/colors.txt",
        "(word:1.2)", "(two words, and more:0.8)", "((a:1.1) b:1.3)", "([[a,b]]:1.2)", r"(a \(b\):1.2)",
        "BREAK", "embedding:name", "<lora:name:0.8>", "<#1>",
    ])
    def test_a_fixed_part_becomes_one_mark_and_comes_back(self, part):
        text = f"a cat, {part}, a dog"
        masked, parts = protect(text)
        assert masked == "a cat, <#1>, a dog"
        assert parts == [part]
        assert restore(masked, parts) == text

    @pytest.mark.parametrize("text", [
        "a cat, a dog", "(a cat), ((a dog))", "[a cat]", "a break in the clouds", "costs $5", r"name \(series\)",
        "(unclosed:1.2",
    ])
    def test_ordinary_text_has_no_marks(self, text):
        assert protect(text) == (text, [])

    def test_marks_are_numbered_in_order(self):
        masked, parts = protect("$a, (b:1.2), $a")
        assert masked == "<#1>, <#2>, <#3>"
        assert parts == ["$a", "(b:1.2)", "$a"]

    @pytest.mark.parametrize("text, intact", [
        ("<#2>, x, <#1>", True),
        ("<#1>", False),
        ("<#1>, <#2>, <#2>", False),
        ("<#1>, <#2>, <#3>", False),
    ])
    def test_every_mark_has_to_occur_exactly_once(self, text, intact):
        assert marks_intact(text, ["a", "b"]) == intact


@pytest.mark.parametrize("answer", [
    "a cat, a dog",
    "Prompt: a cat, a dog",
    "Here is the improved prompt:\n\n\"a cat, a dog\"",
    "```\na cat, a dog\n```",
    "- a cat\n- a dog",
    "a cat,\na dog,",
])
def test_the_wrapping_of_an_answer_is_dropped(answer):
    assert clean_answer(answer) == "a cat, a dog"


class TestImprove:
    def test_fixed_parts_survive(self, answers):
        answers("moody light, <#2>, tabby <#1>")
        assert improve_prompt("$animal, (fog:1.2)") == "moody light, (fog:1.2), tabby $animal"

    def test_the_wish_and_the_weights_are_sent_but_no_path(self, answers):
        backend = answers("<#1>, <#2>, a cat")
        improve_prompt("a cat, (fog:1.2), @@/private/colors.txt", wish=" more mood ")
        text = sent_text(backend)
        assert "more mood" in text and "(fog:1.2)" in text
        assert "private" not in text

    def test_lost_marks_get_exactly_one_more_attempt(self, answers):
        backend = answers("a cat", "a cat, <#1>")
        assert improve_prompt("cat, $style") == "a cat, $style"
        assert len(backend.calls) == 2

        backend = answers("a cat", "a cat", "a cat, <#1>")
        with pytest.raises(LLMResponseException):
            improve_prompt("cat, $style")
        assert len(backend.calls) == 2

    def test_a_cut_off_answer_is_not_repeated(self, answers):
        backend = answers("a ca", "a cat", finish_reason="length")
        with pytest.raises(LLMResponseException):
            improve_prompt("cat")
        assert len(backend.calls) == 1

    def test_the_length_follows_the_model_family(self, answers):
        backend = answers("a cat", "a cat")
        improve_prompt("cat")
        improve_prompt("cat", long_prompts=True)
        assert f"{improver.SHORT_PROMPT_WORDS} words" in sent_text(backend, 0)
        assert f"{improver.LONG_PROMPT_WORDS} words" in sent_text(backend, 1)

    def test_nothing_is_sent_while_the_llm_is_off(self):
        with pytest.raises(LLMUnavailable):
            improve_prompt("cat")


class TestBlacklist:
    def test_a_blocked_part_is_removed_from_the_suggestion(self, answers):
        Blacklist.set_blacklist_mode(BlacklistMode.REMOVE_ENTIRE_TAG)
        answers("a cat, zzqx fur, moonlight, <#1>")
        assert improve_prompt("cat, [[~a,b]]") == "a cat, moonlight, [[~a,b]]"

    def test_a_suggestion_that_loses_a_fixed_part_is_refused(self, answers):
        Blacklist.set_blacklist_mode(BlacklistMode.REMOVE_ENTIRE_TAG)
        answers("a cat, zzqx <#1>")
        with pytest.raises(LLMResponseException):
            improve_prompt("cat, $style")

    def test_exclusion_tags_apply(self, answers, monkeypatch):
        monkeypatch.setattr(Prompter, "EXCLUSION_TAGS", "moon")
        answers("a cat, moonlight")
        assert improve_prompt("cat") == "a cat"

    def test_similarity_applies(self, answers, app_config, monkeypatch):
        app_config.blacklist_prevent_execution = True
        monkeypatch.setattr(Blacklist, "check_similarity", staticmethod(lambda text: (True, 0.9, "blocked")))
        answers("a cat")
        with pytest.raises(LLMResponseException):
            improve_prompt("cat")

    @pytest.mark.parametrize("prompt, wish", [("zzqx, cat", ""), ("cat", "more zzqx")])
    def test_blocked_text_does_not_go_to_a_remote_server(self, answers, prompt, wish):
        backend = answers("a cat", settings=REMOTE)
        with pytest.raises(LLMResponseException):
            improve_prompt(prompt, wish=wish)
        assert backend.calls == []


@pytest.mark.parametrize("arguments, expected", [
    ({}, PRIORITY_INTERACTIVE),
    ({"priority": PRIORITY_BACKGROUND}, PRIORITY_BACKGROUND),
])
def test_the_priority_reaches_the_client(answers, monkeypatch, arguments, expected):
    answers("a cat")
    client = improver.get_llm_client("prompt")
    generate, priorities = client.generate, []

    def record(*args, **kwargs):
        priorities.append(kwargs["priority"])
        return generate(*args, **kwargs)

    monkeypatch.setattr(client, "generate", record)
    improve_prompt("cat", **arguments)
    assert priorities == [expected]


def test_the_improve_mode_can_be_loaded_but_not_selected():
    assert PromptMode.get("IMPROVE") is PromptMode.IMPROVE
    assert PromptMode.IMPROVE.for_selection() is PromptMode.FIXED
    assert PromptMode.SFW.for_selection() is PromptMode.SFW
