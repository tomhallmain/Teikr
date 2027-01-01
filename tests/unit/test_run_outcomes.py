"""How a run is reported to have ended."""

import pytest

import teikr.runs.run_outcomes as outcomes_module
from teikr.runs.job_queue import JobQueue, ServerStagingQueue
from teikr.runs.run_config import RunConfig
from teikr.runs.run_outcomes import CANCELLED, FAILED, FINISHED, REJECTED, RUNNING, RunOutcomes, run_outcomes


@pytest.fixture
def outcomes():
    return RunOutcomes()


def test_a_run_that_has_not_ended_is_not_described(outcomes):
    outcomes.generation_started("a")
    assert outcomes.describe("a") is None
    assert outcomes.describe("unheard of") is None


def test_a_finished_run_counts_its_generations(outcomes):
    outcomes.generation_started("a")
    outcomes.generation_ended("a")
    outcomes.run_ended("a", FINISHED)
    assert outcomes.describe("a") == {"run_state": FINISHED, "generations_succeeded": 1, "generations_failed": 0}


def test_it_is_running_until_its_last_generation_is_done(outcomes):
    outcomes.generation_started("a")
    outcomes.run_ended("a", FINISHED)
    assert outcomes.describe("a")["run_state"] == RUNNING
    outcomes.generation_ended("a")
    assert outcomes.describe("a")["run_state"] == FINISHED


def test_a_run_without_one_successful_generation_failed(outcomes):
    outcomes.generation_started("a")
    outcomes.generation_ended("a", ConnectionError("refused"))
    outcomes.run_ended("a", FINISHED)
    described = outcomes.describe("a")
    assert (described["run_state"], described["reason"]) == (FAILED, "refused")


def test_a_partly_successful_run_finished_and_names_the_error(outcomes):
    for error in (ConnectionError("refused"), None):
        outcomes.generation_started("a")
        outcomes.generation_ended("a", error)
    outcomes.run_ended("a", FINISHED)
    assert outcomes.describe("a") == {
        "run_state": FINISHED, "generations_succeeded": 1, "generations_failed": 1, "reason": "refused"}


def test_an_error_before_any_generation_makes_it_failed(outcomes):
    outcomes.record_error("a", ValueError("unknown workflow"))
    outcomes.run_ended("a", FINISHED)
    assert outcomes.describe("a")["run_state"] == FAILED


def test_a_cancelled_run_is_over_at_once(outcomes):
    outcomes.generation_started("a")
    outcomes.run_ended("a", CANCELLED, "MCP cancel")
    described = outcomes.describe("a")
    assert (described["run_state"], described["reason"]) == (CANCELLED, "MCP cancel")


def test_a_rejected_request_has_no_generations_to_count(outcomes):
    outcomes.run_ended("a", REJECTED, "no models found")
    assert outcomes.describe("a") == {"run_state": REJECTED, "reason": "no models found"}


def test_a_task_that_was_never_submitted_does_not_keep_it_running(outcomes):
    outcomes.generation_started("a")
    outcomes.generation_not_started("a")
    outcomes.run_ended("a", FINISHED)
    assert outcomes.describe("a")["run_state"] == FINISHED


def test_only_the_last_runs_are_kept(outcomes, monkeypatch):
    monkeypatch.setattr(outcomes_module, "MAX_RUNS", 2)
    for run_id in "abc":
        outcomes.run_ended(run_id, FINISHED)
    assert outcomes.describe("a") is None
    assert outcomes.describe("c") is not None


@pytest.mark.parametrize("remove", [lambda queue: queue.cancel(), lambda queue: queue.remove_matching(lambda _job: True)])
def test_removing_from_a_queue_cancels(remove):
    jobs, staging = JobQueue(), ServerStagingQueue()
    job = RunConfig()
    jobs.add(job)
    staging.add("type_a", {}, "weidr", "staged-id")
    remove(jobs)
    remove(staging)
    assert run_outcomes.describe(job.run_id)["run_state"] == CANCELLED
    assert run_outcomes.describe("staged-id")["run_state"] == CANCELLED


def test_jobs_without_an_id_can_be_removed():
    schedules = JobQueue(JobQueue.JOB_QUEUE_PRESETS_KEY)
    schedules.add({"control_net": "a.png"})
    schedules.cancel()
    assert schedules.pending_jobs == []
