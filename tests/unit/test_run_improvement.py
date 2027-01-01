"""Runs whose prompts the LLM improves: what is asked, and how a run ends when
the LLM fails or is cancelled. No server is contacted."""

from types import SimpleNamespace

import pytest

from extensions.llm import PRIORITY_BACKGROUND, LLMGenerationCancelled, LLMUnavailable
from teikr.globals import ArchitectureType, PromptMode
from teikr.runs import run as run_module
from teikr.runs.failure_streak import improvement_failure_streak
from teikr.runs.run import PromptImprovementError, PromptImprovementImpossible, Run
from teikr.runs.run_config import RunConfig
from tests.utils import make_prompter_config, make_run_config


@pytest.fixture
def workflows(monkeypatch):
    """Runs every workflow through a scripted outcome and records its name."""
    seen = []
    outcomes = {}

    def do_workflow(self, workflow, *_args, **_kwargs):
        seen.append(workflow)
        if workflow in outcomes:
            raise outcomes[workflow]

    monkeypatch.setattr(Run, "do_workflow", do_workflow)
    monkeypatch.setattr(run_module.WorkflowPrompt, "setup_workflow", lambda tag, *_args: tag)
    monkeypatch.setattr(run_module.GlobalPrompter, "set_prompter", lambda *_args: None)
    return seen, outcomes


def make_run():
    return Run(make_run_config(workflow_tag="a,b", prompter_config=make_prompter_config()))


def test_a_failed_improvement_ends_the_run(workflows):
    seen, outcomes = workflows
    outcomes["a"] = PromptImprovementError("model gone")
    with pytest.raises(PromptImprovementError):
        make_run().load_and_run([], [])
    assert seen == ["a"]


def test_a_cancelled_improvement_ends_the_run_without_an_error(workflows):
    seen, outcomes = workflows
    outcomes["a"] = LLMGenerationCancelled()
    make_run().load_and_run([], [])
    assert seen == ["a"]


def test_another_failure_goes_on_with_the_next_workflow(workflows):
    seen, outcomes = workflows
    outcomes["a"] = RuntimeError("backend")
    make_run().load_and_run([], [])
    assert seen == ["a", "b"]


def test_cancelling_the_run_cancels_its_llm_request():
    run = make_run()
    closed = []
    run.llm_cancel.register(lambda: closed.append(True))
    run.cancel()
    assert run.llm_cancel.is_cancelled
    assert closed == [True]


@pytest.fixture
def llm(monkeypatch):
    """A scripted LLM: records the requests and answers or raises ``answer``,
    after the ``failures`` have been raised one by one. Waiting is recorded."""
    state = SimpleNamespace(
        calls=[], answer="better", failures=[], waits=[], refusing=0,
        settings=SimpleNamespace(is_remote=False, daily_request_limit=0, resolved_base_url="https://llm.example"))

    def improve(prompt, **kwargs):
        state.calls.append((prompt, kwargs))
        if state.failures:
            raise state.failures.pop(0)
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    monkeypatch.setattr(run_module, "improve_prompt", improve)

    def is_failing():
        state.refusing -= 1
        return state.refusing >= 0

    def wait(self, timeout):
        state.waits.append(timeout)
        return self.is_cancelled

    monkeypatch.setattr(
        run_module, "get_llm_client", lambda purpose: SimpleNamespace(settings=state.settings, is_failing=is_failing))
    monkeypatch.setattr(run_module.CancelToken, "wait", wait)
    return state


def improving_run(**kwargs):
    arguments = dict(software_type="ComfyUI", improve_prompts=True, improve_wish="more mood", total=1)
    return Run(make_run_config(**{**arguments, **kwargs}))


def rewriter(run, architectures=(ArchitectureType.SDXL,), redo=False):
    gen_config = SimpleNamespace(
        is_redo_prompt=lambda: redo,
        models=[SimpleNamespace(get_architecture_type=lambda a=a: a) for a in architectures])
    return run._prompt_rewriter(gen_config, PromptMode.SFW)


def test_a_run_asks_for_nothing_unless_switched_on(llm):
    assert rewriter(improving_run(improve_prompts=False)) is None
    assert rewriter(improving_run(), redo=True) is None


def test_what_the_llm_is_asked(llm):
    run = improving_run()
    improvement_failure_streak.record_failure(RuntimeError("earlier"))
    assert rewriter(run)("a cat", frozenset({"a cat"})) == "better"
    assert llm.calls == [("a cat", dict(
        wish="more mood", long_prompts=False, prompt_mode=PromptMode.SFW, user_tags=frozenset({"a cat"}),
        cancel=run.llm_cancel, priority=PRIORITY_BACKGROUND))]
    assert improvement_failure_streak.snapshot()[0] == 0


@pytest.mark.parametrize("software, architectures, expected", [
    ("ComfyUI", [ArchitectureType.FLUX], True),
    ("ComfyUI", [ArchitectureType.FLUX, ArchitectureType.SDXL], False),
    ("OpenAI", [ArchitectureType.UNKNOWN], True),
])
def test_long_prompts_need_every_model_to_take_them(llm, software, architectures, expected):
    rewriter(improving_run(software_type=software), architectures)("a cat", frozenset())
    assert llm.calls[0][1]["long_prompts"] is expected


@pytest.mark.parametrize("error", [LLMUnavailable("gone"), RuntimeError("gone")])
def test_a_prompt_is_given_up_after_several_attempts(llm, error):
    llm.answer = error
    with pytest.raises(PromptImprovementError, match="gone"):
        rewriter(improving_run())("a cat", frozenset())
    assert len(llm.calls) == 3
    assert llm.waits == [5, 15]


def test_a_later_attempt_can_succeed(llm):
    llm.failures = [LLMUnavailable("gone"), LLMUnavailable("gone")]
    assert rewriter(improving_run())("a cat", frozenset()) == "better"
    assert [prompt for prompt, _kwargs in llm.calls] == ["a cat"] * 3


def test_attempts_wait_while_the_client_refuses_requests(llm):
    llm.refusing = 2
    assert rewriter(improving_run())("a cat", frozenset()) == "better"
    assert llm.waits == [1, 1]
    assert len(llm.calls) == 1


def test_cancelling_ends_the_wait_for_another_attempt(llm, monkeypatch):
    run = improving_run()
    llm.answer = LLMUnavailable("gone")
    monkeypatch.setattr(run_module.CancelToken, "wait", lambda self, timeout: self.cancel())
    with pytest.raises(LLMGenerationCancelled):
        rewriter(run)("a cat", frozenset())
    assert len(llm.calls) == 1


class ScriptedPrompter:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)

    def generate_prompt(self):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_a_prompt_that_cannot_be_improved_is_replaced_by_the_next():
    failed = PromptImprovementError("gone")
    assert improving_run()._generate_prompt(ScriptedPrompter(failed, failed, ("b", ""))) == ("b", "")


def test_the_run_ends_when_prompts_keep_failing():
    prompter = ScriptedPrompter(*[PromptImprovementError("gone")] * 3, ("b", ""))
    with pytest.raises(PromptImprovementError):
        improving_run()._generate_prompt(prompter)
    assert len(prompter.outcomes) == 1


def test_the_run_ends_at_once_when_trying_again_cannot_help():
    prompter = ScriptedPrompter(PromptImprovementImpossible("off"), ("b", ""))
    with pytest.raises(PromptImprovementImpossible):
        improving_run()._generate_prompt(prompter)
    assert len(prompter.outcomes) == 1


def test_a_switched_off_llm_is_not_asked_again(llm, monkeypatch):
    def off(purpose):
        raise LLMUnavailable("off")

    monkeypatch.setattr(run_module, "get_llm_client", off)
    with pytest.raises(PromptImprovementImpossible, match="off"):
        rewriter(improving_run())("a cat", frozenset())
    assert llm.waits == []


def test_a_reached_daily_limit_ends_the_run(llm, monkeypatch):
    llm.settings.is_remote, llm.settings.daily_request_limit = True, 5
    monkeypatch.setattr(run_module, "request_counts", lambda settings: (0, 5))
    with pytest.raises(PromptImprovementImpossible):
        rewriter(improving_run())("a cat", frozenset())
    assert llm.calls == []


def test_an_answer_after_the_run_was_cancelled_is_dropped(llm):
    run = improving_run()
    run.cancel()
    with pytest.raises(LLMGenerationCancelled):
        rewriter(run)("a cat", frozenset())


@pytest.mark.parametrize("remote, limit, total, allowed", [
    (True, 0, -1, False), (True, 50, -1, True), (False, 0, -1, True), (True, 0, 3, True),
])
def test_an_endless_run_on_a_remote_server_needs_a_daily_limit(llm, monkeypatch, remote, limit, total, allowed):
    llm.settings.is_remote, llm.settings.daily_request_limit = remote, limit
    monkeypatch.setattr(run_module, "request_counts", lambda settings: (0, 0))
    rewrite = rewriter(improving_run(total=total))
    if allowed:
        assert rewrite("a cat", frozenset()) == "better"
    else:
        with pytest.raises(PromptImprovementImpossible):
            rewrite("a cat", frozenset())
        assert llm.calls == []


def test_a_queued_run_keeps_switch_and_wish():
    stored = improving_run(workflow_tag="x").args.to_dict()
    restored = RunConfig.from_dict(stored)
    assert (restored.improve_prompts, restored.improve_wish) == (True, "more mood")


def test_a_queued_run_with_the_improve_mode_is_switched_on():
    stored = make_run_config(workflow_tag="x", prompter_config=make_prompter_config(PromptMode.IMPROVE)).to_dict()
    restored = RunConfig.from_dict(stored)
    assert restored.improve_prompts is True
    assert restored.prompter_config.prompt_mode is PromptMode.FIXED
