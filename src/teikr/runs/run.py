import datetime
from copy import deepcopy
import sys
import time
from typing import Optional

from teikr.globals import Globals, PromptMode, ResolutionGroup, WorkflowType, ArchitectureType, SoftwareType # must import first
from extensions.llm import PRIORITY_BACKGROUND, CancelToken, LLMGenerationCancelled, LLMResponseException
from extensions.llm.usage import counts as request_counts
from teikr.generators.base import BaseImageGenerator
from teikr.generators.comfy import ComfyGen
from teikr.models.control_nets import get_control_nets, redo_files, ControlNet
from teikr.runs.gen_config import GenConfig, MultiGenProgressTracker
from teikr.models.ip_adapters import get_ip_adapters, IPAdapter
from teikr.prompts.prompter_configuration import PrompterConfiguration
from teikr.llm.settings import PURPOSE_PROMPT, get_llm_client
from teikr.prompts.prompt_improver import improve_prompt
from teikr.prompts.prompter import GlobalPrompter, Prompter
from teikr.models.source_prompts import SourcePrompt, get_source_prompts
from teikr.models.model import Model
from teikr.models.resolution import Resolution
from teikr.runs.run_config import RunConfig
from teikr.generators.sdwebui import SDWebuiGen
from teikr.runs.failure_streak import improvement_failure_streak
from teikr.runs.run_outcomes import run_outcomes
from teikr.presets.timed_schedules_manager import timed_schedules_manager, ScheduledShutdownException
from teikr.workflow_prompts.base import WorkflowPrompt
from teikr.config import config
from lib.logging_setup import get_logger
from lib.translations import _
from lib.utils import Utils

logger = get_logger("runs.run")

prompt_list = [
]


class MissingImageError(Exception):
    """A run's workflow needs an image and none of the files it names exists.

    A fault of that one run, not of the backend: the queue skips it and goes on
    rather than counting it towards a pause.
    """


class PromptImprovementError(Exception):
    """The LLM repeatedly gave no usable improvement of a prompt.

    Leaving the run, it ends the whole of it: going on would generate from the
    original prompt.
    """


class PromptImprovementImpossible(PromptImprovementError):
    """Trying again cannot help: the LLM is off, misconfigured or at its daily limit."""


class Run:
    #: Seconds before each further attempt to have the LLM improve a prompt.
    LLM_RETRY_DELAYS = (5, 15)
    #: Prompts in a row the LLM can fail to improve before the run ends.
    PROMPTS_BEFORE_ENDING = 3

    def __init__(
        self,
        args: RunConfig,
        ui_callbacks = None,
        delay_after_last_run: bool = True,
    ):
        # The run config's id, so the handle a client was given at accept time
        # and the id this run answers to are one thing rather than two.
        self.id = getattr(args, "run_id", None) or str(time.time())
        self.is_complete = False
        self.is_cancelled = False
        #: Set when the application ending cancelled this run, which leaves it
        #: eligible to be queued again at the next start.
        self.cancelled_for_shutdown = False
        #: The first reason given for cancelling.
        self.cancel_reason: Optional[str] = None
        #: Passed to the run's LLM requests; cancel() ends the one in flight.
        self.llm_cancel = CancelToken()
        self.delay_after_last_run = delay_after_last_run
        self.args = args
        self.prompter_config = args.prompter_config
        self.last_config = None
        self.ui_callbacks = ui_callbacks
        self.progress_tracker = None  # Will be set upon execution

    def print(self, *args):
        if config.debug:
            logger.debug(" ".join(str(a) for a in args))

    def is_infinite(self):
        return self.args.total == -1

    def run(
        self,
        gen: BaseImageGenerator,
        original_positive: str,
        original_negative: str,
        prompt_image_path: str = "",
    ) -> None:
        gen_config = gen.gen_config
        gen_config.prompt_image_path = prompt_image_path or ""
        prompter = GlobalPrompter.prompter_instance
        gen_config.positive, gen_config.negative = self._generate_prompt(
            prompter,
            original_positive,
            original_negative,
            related_image_path=prompt_image_path,
            rewrite=self._prompt_rewriter(gen_config, prompter.prompt_mode),
        )
        gen_config.user_tags = prompter.last_user_tags
        gen_config.similarity_choices = prompter.last_similarity_choices

        self.print(str(gen_config))

        # An identical config would regenerate the same image. Nothing can vary
        # it from here, so this is a caller error rather than something to retry.
        if self.last_config and gen_config == self.last_config:
            raise Exception(
                "Invalid state - config matches the last one, so the run cannot vary."
            )

        if gen_config.prompts_match(self.last_config) or gen_config.validate(self.ui_callbacks):
            gen.run()

        if gen_config.maximum_gens() > 10:
            self.print(f"Large config with maximum gens {config.maximum_gens()} - skipping loop.")
            return

        self.last_config = deepcopy(gen.gen_config)

    def _prompt_rewriter(self, gen_config: GenConfig, prompt_mode: PromptMode):
        """What has the LLM improve a prompt of this run, or None when the run
        does not ask for it or takes its prompt from the image it redoes."""
        if not self.args.improve_prompts or gen_config.is_redo_prompt():
            return None
        # One prompt serves every model of the run. Cloud models have no known
        # architecture, and read long prompts.
        long_prompts = (SoftwareType[self.args.software_type].is_cloud()
                        or all(model.get_architecture_type().takes_long_prompts() for model in gen_config.models))

        def rewrite(positive: str, user_tags: frozenset[str]) -> str:
            return self._improve(positive, user_tags, prompt_mode, long_prompts)

        return rewrite

    def _generate_prompt(self, prompter: Prompter, *args, **kwargs) -> tuple[str, str]:
        """The next prompt. One the LLM cannot improve is left out and another
        generated in its place, until PROMPTS_BEFORE_ENDING in a row failed."""
        failed = 0
        while True:
            try:
                return prompter.generate_prompt(*args, **kwargs)
            except PromptImprovementImpossible:
                raise
            except PromptImprovementError as e:
                failed += 1
                if failed >= Run.PROMPTS_BEFORE_ENDING:
                    raise
                logger.warning(_("Left out a prompt the LLM could not improve: {0}").format(e))

    def _improve(self, positive: str, user_tags: frozenset[str], prompt_mode: PromptMode, long_prompts: bool) -> str:
        """The improved prompt, asked for again after a failure.

        Raises PromptImprovementError when every attempt failed,
        PromptImprovementImpossible when another cannot succeed and
        LLMGenerationCancelled when the run was cancelled meanwhile."""
        self._show_progress(_("Waiting for the LLM..."))
        attempt = 1
        while True:
            client = self._llm_client()
            # The client refuses requests for a while after several failures;
            # refused ones would use up the attempts.
            while client.is_failing():
                self._wait_for_llm(1)
            try:
                improved = improve_prompt(
                    positive, wish=self.args.improve_wish, long_prompts=long_prompts, prompt_mode=prompt_mode,
                    user_tags=user_tags, cancel=self.llm_cancel, priority=PRIORITY_BACKGROUND,
                )
                break
            except LLMGenerationCancelled:
                raise
            except Exception as e:
                if not isinstance(e, LLMResponseException):
                    logger.exception(_("LLM request failed: {0}").format(e))
                if attempt > len(Run.LLM_RETRY_DELAYS):
                    raise PromptImprovementError(str(e)) from e
                logger.warning(_("The LLM could not improve a prompt, trying again: {0}").format(e))
            self._show_progress(_("The LLM failed, trying again..."))
            self._wait_for_llm(Run.LLM_RETRY_DELAYS[attempt - 1])
            attempt += 1
        self.llm_cancel.raise_if_cancelled()
        improvement_failure_streak.record_success()
        return improved

    def _llm_client(self):
        """Raises PromptImprovementImpossible when the settings or the daily
        limit rule out any request."""
        try:
            client = get_llm_client(PURPOSE_PROMPT)
        except LLMResponseException as e:
            raise PromptImprovementImpossible(str(e)) from e
        settings = client.settings
        limit = settings.daily_request_limit
        if settings.is_remote and self.is_infinite() and not limit:
            raise PromptImprovementImpossible(_(
                "An endless run with an LLM server on another machine needs a limit of "
                "requests per day. Set one in the LLM settings."
            ))
        if settings.is_remote and limit and request_counts(settings)[1] >= limit:
            raise PromptImprovementImpossible(
                _("The daily limit of {0} LLM requests to {1} is reached").format(limit, settings.resolved_base_url))
        return client

    def _wait_for_llm(self, seconds: float) -> None:
        self.llm_cancel.wait(seconds)
        self.llm_cancel.raise_if_cancelled()

    def _show_progress(self, text: str) -> None:
        if self.ui_callbacks is not None:
            self.ui_callbacks.update_progress(override_text=text)

    def finalize_gen(
        self,
        gen: BaseImageGenerator,
        original_positive: str,
        original_negative: str,
        prompt_image_path: str = "",
    ) -> None:
        self.print("Filling expected number of generations due to skips.")
        gen.gen_config.set_countdown_mode()
        while gen.gen_config.countdown_value > 0:
            self.run(gen, original_positive, original_negative, prompt_image_path=prompt_image_path)
        gen.gen_config.reset_countdown_mode()

    def construct_gen(
        self,
        workflow: str | WorkflowType,
        positive_prompt: str,
        negative_prompt: str,
        control_nets: list[ControlNet],
        ip_adapters: list[IPAdapter],
    ) -> ComfyGen | SDWebuiGen:
        if SoftwareType[self.args.software_type].is_cloud():
            return self._construct_cloud_gen(workflow, positive_prompt, negative_prompt)

        models = Model.get_models(self.args.model_tags,
                                  default_tag=Model.get_default_model_tag(workflow),
                                  inpainting=self.args.inpainting)
        loras = Model.get_models(self.args.lora_tags, is_lora=True,
                                 default_tag=models[0].get_default_lora(),
                                 inpainting=self.args.inpainting,
                                 architecture_type=models[0].architecture_type)
        resolution_group = ResolutionGroup.get(self.args.resolution_group)
        resolutions = Resolution.get_resolutions(self.args.res_tags,
                                                 architecture_type=models[0].architecture_type,
                                                 resolution_group=resolution_group)
        gen_config = GenConfig(
            workflow_id=workflow, models=models, loras=loras, n_latents=self.args.n_latents,
            control_nets=control_nets, ip_adapters=ip_adapters,
            positive=positive_prompt, negative=negative_prompt, resolutions=resolutions,
            run_config=self.args,
        )
        sw = SoftwareType[self.args.software_type]
        if sw == SoftwareType.ComfyUI:
            gen = ComfyGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.SDWebUI:
            gen = SDWebuiGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.Forge:
            from teikr.generators.forge import ForgeGen
            gen = ForgeGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.SDNext:
            from teikr.generators.sdnext import SDNextGen
            gen = SDNextGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.SwarmUI:
            from teikr.generators.swarmui import SwarmUIGen
            gen = SwarmUIGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.InvokeAI:
            from teikr.generators.invokeai import InvokeAIGen
            gen = InvokeAIGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.Fooocus:
            from teikr.generators.fooocus import FooocusGen
            gen = FooocusGen(gen_config, self.ui_callbacks)
        else:
            raise Exception(f"Unhandled software type: {self.args.software_type}")
        return gen

    def _construct_cloud_gen(
        self,
        workflow: str | WorkflowType,
        positive_prompt: str,
        negative_prompt: str,
    ):
        model_tag = (self.args.model_tags or "").split(",")[0].strip()
        model = Model(id=model_tag) if model_tag else Model(id="default")
        resolution_group = ResolutionGroup.get(self.args.resolution_group)
        resolutions = Resolution.get_resolutions(
            self.args.res_tags,
            architecture_type=ArchitectureType.UNKNOWN,
            resolution_group=resolution_group,
        )
        gen_config = GenConfig(
            workflow_id=workflow,
            models=[model],
            n_latents=self.args.n_latents,
            positive=positive_prompt,
            negative=negative_prompt,
            resolutions=resolutions,
            run_config=self.args,
        )
        sw = SoftwareType[self.args.software_type]
        if sw == SoftwareType.StabilityAI:
            from teikr.generators.stability_ai import StabilityAIGen
            return StabilityAIGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.BFLFlux:
            from teikr.generators.bfl import BFLGen
            return BFLGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.FalAI:
            from teikr.generators.fal_ai import FalAIGen
            return FalAIGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.HuggingFace:
            from teikr.generators.huggingface import HuggingFaceGen
            return HuggingFaceGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.Replicate:
            from teikr.generators.replicate import ReplicateGen
            return ReplicateGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.OpenAI:
            from teikr.generators.openai_gen import OpenAIGen
            return OpenAIGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.Grok:
            from teikr.generators.grok import GrokGen
            return GrokGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.GoogleImagen:
            from teikr.generators.google_imagen import GoogleImagenGen
            return GoogleImagenGen(gen_config, self.ui_callbacks)
        elif sw == SoftwareType.Ideogram:
            from teikr.generators.ideogram import IdeogramGen
            return IdeogramGen(gen_config, self.ui_callbacks)
        else:
            raise Exception(f"Unknown cloud software type: {sw}")

    def do_workflow(
        self,
        workflow: str | WorkflowType,
        positive_prompt: str,
        negative_prompt: str,
        control_nets: list[ControlNet],
        ip_adapters: list[IPAdapter],
        prompt_image_path: str = "",
    ) -> None:  # gen type is BaseImageGenerator; local variable only
        if self.is_cancelled:
            return
        gen = self.construct_gen(workflow, positive_prompt, negative_prompt, control_nets, ip_adapters)
        self.last_config = None
        count = 0

        try:
            while not self.is_cancelled:
                self.run(gen, positive_prompt, negative_prompt, prompt_image_path=prompt_image_path)
                if not gen.has_run_one_workflow:
                    continue
                # If some of the prompts are skipped, need to fill the gaps if we are not running infinitely
                if self.args.total > -1 and gen.gen_config is not None and gen.gen_config.has_skipped():
                    self.finalize_gen(gen, positive_prompt, negative_prompt, prompt_image_path=prompt_image_path)
                if self.last_config is None:
                    return
                count += 1
                if self.args.total:
                    if self.args.total > -1 and count == self.args.total:
                        self.print(f"Reached maximum requested iterations: {self.args.total}")
                        if self.progress_tracker:
                            self.progress_tracker.update_progress(count, self.args.total, workflow, gen.gen_config)
                        elif self.ui_callbacks is not None:
                            self.ui_callbacks.update_progress(count, self.args.total, batch_limit=self.args.batch_limit)
                            remaining = self.args.total - count + 1 if self.args.total > 0 else 0
                            self.ui_callbacks.update_time_estimation(workflow, gen.gen_config, remaining)
                        if self.delay_after_last_run:
                            # print(Utils.format_red("WILL SLEEP AFTER LAST RUN."))
                            self._sleep_for_delay(maximum_gens=gen.gen_config.maximum_gens() / 2, gen=gen) # NOTE halving the delay here
                        return
                    else:
                        if self.args.total == -1:
                            self.print("Running until cancelled or total iterations reached")
                        else:
                            self.print(f"On iteration {count} of {self.args.total} - continuing.")
                        if self.progress_tracker:
                            self.progress_tracker.update_progress(count, self.args.total, workflow, gen.gen_config)
                        elif self.ui_callbacks is not None:
                            self.ui_callbacks.update_progress(count, self.args.total, batch_limit=self.args.batch_limit)
                            remaining = self.args.total - count + 1 if self.args.total > 0 else 0
                            self.ui_callbacks.update_time_estimation(workflow, gen.gen_config, remaining)
                self._sleep_for_delay(maximum_gens=gen.gen_config.maximum_gens(), gen=gen)
        except KeyboardInterrupt:
            pass

    def _sleep_for_delay(self, maximum_gens: int = 1, gen=None) -> None:
        """Pause before the next iteration for the configured delay.

        ``config.force_delay`` chooses what an early finish does. On, the
        interval is a hold: ``gen.run`` returns as soon as work is queued, and
        the next iteration still waits out the rest even when that work has
        already finished. Off, the interval is a ceiling. The loop continues
        once the dispatched work is idle, after a short floor so a backend
        that fails immediately is not retried at loop speed. A backend that
        never releases its count is not waited on past the ceiling. Without
        *gen* there is nothing to observe, so the full interval is waited
        either way.

        Cancellation ends the wait. With auto-run off there is no pacing.
        """
        if not self.args.auto_run:
            return
        ceiling = maximum_gens * Globals.GENERATION_DELAY_TIME_SECONDS
        if ceiling <= 0:
            return
        force_delay = config.force_delay
        if force_delay or gen is None:
            self.print(f"Sleeping for {ceiling} seconds.")
        else:
            self.print(f"Waiting up to {ceiling} seconds for generations to finish.")
        waited = 0
        while waited < ceiling and not self.is_cancelled:
            time.sleep(1)
            waited += 1
            if (not force_delay
                    and gen is not None
                    and waited >= Globals.MINIMUM_PACING_SECONDS
                    and gen.pending_counter <= 0):
                self.print(f"Generations finished after {waited}s; continuing.")
                return

    def load_and_run(
        self,
        control_nets: list[ControlNet],
        ip_adapters: list[IPAdapter],
        source_prompt: SourcePrompt | None = None,
    ) -> None:
        if self.is_cancelled:
            return
        positive_prompt = self.args.positive_prompt if self.args.positive_prompt else Globals.DEFAULT_POSITIVE_PROMPT
        base_negative = "" if Globals.OVERRIDE_BASE_NEGATIVE else str(Globals.DEFAULT_NEGATIVE_PROMPT)
        negative_prompt = self.args.negative_prompt if self.args.negative_prompt else base_negative
        prompt_image_path = ""
        prompter_config = self.prompter_config
        restore_user_tags = False
        prior_positive_tags = ""
        prior_negative_tags = ""
        prior_tags_apply_to_start = Prompter.TAGS_APPLY_TO_START
        if source_prompt is not None:
            prompt_image_path = source_prompt.image_path
            add_user_prompt = bool(getattr(self.args, "source_prompts_add_user_prompt", False))
            # Source-prompt runs should be generated by TAKE mode.
            prompter_config = deepcopy(self.prompter_config)
            prompter_config.prompt_mode = PromptMode.TAKE
            if not add_user_prompt:
                restore_user_tags = True
                prior_positive_tags = Prompter.POSITIVE_TAGS
                prior_negative_tags = Prompter.NEGATIVE_TAGS
                Prompter.set_positive_tags("")
                Prompter.set_negative_tags("")
                positive_prompt = ""
                negative_prompt = ""

        try:
            GlobalPrompter.set_prompter(prompter_config, Globals.PROMPTER_GET_SPECIFIC_LOCATIONS, Globals.PROMPTER_GET_SPECIFIC_TIMES, prompt_list)

            if self.args.auto_run:
                self.print("Auto-run mode set.")

            self.print("Running prompt mode: " + str(prompter_config.prompt_mode))

            workflow_tags = self.args.redo_files.split(",") if self.args.redo_files else self.args.workflow_tag.split(",")
            for workflow_tag in workflow_tags:
                if self.is_cancelled:
                    break
                workflow = WorkflowPrompt.setup_workflow(workflow_tag, control_nets, ip_adapters)
                try:
                    self.do_workflow(
                        workflow,
                        positive_prompt,
                        negative_prompt,
                        control_nets,
                        ip_adapters,
                        prompt_image_path=prompt_image_path,
                    )
                except PromptImprovementError:
                    raise
                except LLMGenerationCancelled:
                    break
                except Exception as e:
                    run_outcomes.record_error(self.id, e)
                    from lib.image_converter import ImageHandlingError
                    if not isinstance(e, ImageHandlingError):
                        logger.exception(f"Workflow {workflow_tag} failed: {e}")
        finally:
            if restore_user_tags:
                Prompter.set_positive_tags(prior_positive_tags)
                Prompter.set_negative_tags(prior_negative_tags)
                Prompter.set_tags_apply_to_start(prior_tags_apply_to_start)

    #: Windows' MAX_PATH, counting the terminating null. A longer path is not
    #: found unless long path support is enabled for the process.
    WINDOWS_MAX_PATH = 260

    @staticmethod
    def describe_image_path(path) -> str:
        """*path* for a message, with its length when Windows may not open it."""
        text = str(path)
        if sys.platform == "win32" and len(text) >= Run.WINDOWS_MAX_PATH:
            return _("{0} ({1} characters, over the Windows limit of {2})").format(
                text, len(text), Run.WINDOWS_MAX_PATH - 1)
        return text

    @staticmethod
    def require_existing_images(workflow_type, items: list, required_workflows, is_dir: bool) -> None:
        """Refuse a run whose workflow needs an image when none of *items* exists.

        Only for paths given by hand: a directory's files come from a glob. The
        run would otherwise reach the backend with the image left blank.
        """
        if is_dir or workflow_type not in required_workflows:
            return
        given = [item for item in items if item is not None and getattr(item, "id", None)]
        if not given or any(item.is_valid() for item in given):
            return
        paths = ", ".join(Run.describe_image_path(item.id) for item in given)
        raise MissingImageError(_("Workflow '{0}' needs an image, but none of these files exists: {1}").format(
            workflow_type.get_translation(), paths))

    @staticmethod
    def _group_for_iteration(items: list, should_iterate: bool, is_valid, skip_validation: bool = False) -> list[list]:
        """Group adapters into the units a single generation consumes.

        *skip_validation* is for directory mode: those paths came from a glob, so
        existence is already guaranteed, and running is_valid() over them would
        construct every adapter object up front -- defeating the lazy list. Each
        group is then built by index, so only the adapters actually reached get
        constructed. Manually entered paths keep the filter, since those may not
        exist.
        """
        if skip_validation:
            if should_iterate:
                return [[items[i]] for i in range(len(items))]
            return [items]
        valid_items = []
        for item in items:
            if is_valid(item):
                valid_items.append(item)
            else:
                # Dropped here, the workflow later finds no image and sends
                # its LoadImage node empty, which ComfyUI resolves to its whole
                # input folder. Say which path it was while it is still known.
                logger.warning(_("Image not found, not used: {0}").format(
                    Run.describe_image_path(getattr(item, "id", item))))
        if should_iterate:
            return [[item] for item in valid_items]
        return [valid_items]

    @staticmethod
    def _source_prompt_group(source_prompts: list[SourcePrompt], should_iterate: bool) -> list[SourcePrompt | None]:
        valid_prompts = [sp for sp in source_prompts if sp.has_valid_path()]
        if should_iterate:
            return valid_prompts
        if len(valid_prompts) > 1:
            logger.warning("Multiple source prompt files provided without directory mode; using the first file only.")
        return [valid_prompts[0]] if len(valid_prompts) > 0 else [None]

    def _iter_generation_combinations(
        self,
        control_nets: list[ControlNet],
        ip_adapters: list[IPAdapter],
        source_prompts: list[SourcePrompt],
        iterate_control_nets: bool,
        iterate_ip_adapters: bool,
        iterate_source_prompts: bool,
    ):
        control_groups = self._group_for_iteration(
            control_nets, iterate_control_nets, lambda c: c.is_valid(),
            skip_validation=iterate_control_nets,
        )
        ip_groups = self._group_for_iteration(
            ip_adapters, iterate_ip_adapters, lambda i: i.is_valid(),
            skip_validation=iterate_ip_adapters,
        )
        source_groups = self._source_prompt_group(source_prompts, iterate_source_prompts)
        for control_group in control_groups:
            for ip_group in ip_groups:
                for source_prompt in source_groups:
                    yield control_group, ip_group, source_prompt

    def execute(self) -> None:
        logger.info("Executing run submitted by user at " + time.strftime("%Y-%m-%d %H:%M:%S", self.args.start_time))
        
        # Check for scheduled shutdown before starting execution
        try:
            timed_schedules_manager.check_for_shutdown_request(datetime.datetime.now())
        except ScheduledShutdownException as e:
            logger.error(f"Scheduled shutdown requested: {e}")
            raise e
        
        self.is_complete = False
        self.is_cancelled = False
        self.cancelled_for_shutdown = False
        self.cancel_reason = None
        self.llm_cancel = CancelToken()
        Model.load_all()
        Model.set_lora_strength(Globals.DEFAULT_LORA_STRENGTH)
        prompter_config = PrompterConfiguration(prompt_mode=PromptMode.FIXED) if self.args.prompter_override else self.args.prompter_config
        Model.set_model_presets(prompter_config.prompt_mode)
        Globals.SKIP_CONFIRMATIONS = self.args.auto_run

        control_nets, is_dir_controlnet = get_control_nets(Utils.split(self.args.control_nets, ",") if self.args.control_nets and self.args.control_nets != "" else None, app_actions=self.ui_callbacks)
        ip_adapters, is_dir_ipadapter = get_ip_adapters(Utils.split(self.args.ip_adapters, ",") if self.args.ip_adapters and self.args.ip_adapters != "" else None, app_actions=self.ui_callbacks)
        workflow_type = self.args._get_workflow_type()
        Run.require_existing_images(workflow_type, ip_adapters,
                                    RunConfig.IP_ADAPTER_REQUIRED_WORKFLOWS, is_dir_ipadapter)
        Run.require_existing_images(workflow_type, control_nets,
                                    RunConfig.CONTROL_NET_REQUIRED_WORKFLOWS, is_dir_controlnet)
        source_prompt_files = Utils.split(self.args.source_prompts, ",") if self.args.source_prompts and self.args.source_prompts != "" else None
        source_prompts, is_dir_source_prompt = get_source_prompts(source_prompt_files, app_actions=self.ui_callbacks)

        iterate_source_prompts = is_dir_source_prompt or (source_prompt_files is not None and len(source_prompt_files) > 1)
        iterate_any_dimension = is_dir_controlnet or is_dir_ipadapter or iterate_source_prompts

        total_adapter_iterations = 1
        if iterate_any_dimension:
            self.delay_after_last_run = True
            if self.args.total < 1:
                raise Exception("Infinite run not possible when iterating adapter/prompt source files")
            
            # Create progress tracker for directory processing.
            # Directory paths come from glob so existence is guaranteed -- filtering
            # on is_valid() here would construct every adapter object just to count
            # them, which is what the lazy list exists to avoid.
            if is_dir_controlnet:
                total_adapter_iterations *= len(control_nets)
            if is_dir_ipadapter:
                total_adapter_iterations *= len(ip_adapters)
            if iterate_source_prompts:
                source_count = len([sp for sp in source_prompts if sp.has_valid_path()])
                total_adapter_iterations *= source_count

        self.progress_tracker = MultiGenProgressTracker(
            total_adapter_iterations=total_adapter_iterations,
            total_per_adapter=self.args.total,
            ui_callbacks=self.ui_callbacks,
            batch_limit=self.args.batch_limit
        )

        for control_group, ip_group, source_prompt in self._iter_generation_combinations(
            control_nets=control_nets,
            ip_adapters=ip_adapters,
            source_prompts=source_prompts,
            iterate_control_nets=is_dir_controlnet,
            iterate_ip_adapters=is_dir_ipadapter,
            iterate_source_prompts=iterate_source_prompts,
        ):
            if self.is_cancelled or not self.progress_tracker.should_continue():
                if not self.progress_tracker.should_continue():
                    self.print(
                        f"Batch limit reached: "
                        f"{self.progress_tracker.current_adapter_iteration}/{self.progress_tracker.batch_limit}"
                    )
                break

            if is_dir_controlnet and len(control_group) == 1:
                self.print(f"Running control net - {control_group[0]}")
            if is_dir_ipadapter and len(ip_group) == 1:
                self.print(f"Running ip adapter - {ip_group[0]}")
            if source_prompt is not None:
                self.print(f"Running source prompt from image - {source_prompt.image_path}")

            self.load_and_run(control_group, ip_group, source_prompt=source_prompt)
            if iterate_any_dimension:
                self.progress_tracker.next_adapter()

        self.is_complete = True

    def cancel(self, reason: Optional[str] = None, for_shutdown: bool = False) -> None:
        cancel_message = "Canceling..."
        if reason is not None:
            cancel_message += f" {reason}"
        self.print(cancel_message)
        self.is_cancelled = True
        self.cancelled_for_shutdown = for_shutdown
        self.cancel_reason = self.cancel_reason or reason
        self.llm_cancel.cancel()
        # TODO send cancel/delete call to ComfyUI for all previously started prompts
