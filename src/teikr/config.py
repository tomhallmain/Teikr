import json
import os
import re
import shutil

from lib.logging_setup import (
    adopt_legacy_file, app_data_dir, get_logger, relocate_legacy_app_data_path,
    set_log_file_encryption, set_logger_level,
)
from lib.translations import _
from teikr.app_paths import IS_BUILD, REPO_ROOT, concepts_dir, resolve_user_path, resource_path
from teikr.runs.failure_streak import DEFAULT_PAUSE_AFTER_FAILURES

logger = get_logger("config")

#: A placeholder in a configured path: ``{HOME}`` or a name from path_variables.
_PATH_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


class Config:
    #: The repo's configs/ folder, the legacy location a config.json is
    #: migrated from.
    LEGACY_CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")
    #: Shipped with the package; seeds a user's config.json on first run.
    EXAMPLE_CONFIG_LOC = resource_path("src", "teikr", "data", "config_example.json")

    # Registry of config keys the Config dialog exposes as editable.
    # Maps key → expected Python type for coercion:
    #   bool  — checkbox; value supplied as Python bool
    #   int   — line edit; coerced with int()
    #   float — line edit; coerced with float()
    #   str   — line edit; stored as stripped string
    #   None  — nullable str: empty string is stored as Python None
    DIALOG_FIELDS: dict[str, type | None] = {
        # Backend URLs
        "comfyui_url":                      None,
        "sd_webui_url":                     None,
        "forge_url":                        None,
        "sdnext_url":                       None,
        "swarmui_url":                      None,
        "invokeai_url":                     None,
        "fooocus_url":                      None,
        # Save paths
        "sd_webui_save_path":               str,
        "forge_save_path":                  str,
        "sdnext_save_path":                 str,
        "swarmui_save_path":                str,
        "invokeai_save_path":               str,
        "fooocus_save_path":                str,
        # Directories
        "models_dir":                       str,
        "img_dir":                          None,
        "img_temps_dir":                    None,
        "ipadapter_dir":                    None,
        "comfyui_loc":                      None,
        "comfyui_output_dir":               None,
        "sd_webui_loc":                     None,
        "forge_loc":                        None,
        "sdnext_loc":                       None,
        "fooocus_loc":                      None,
        "invokeai_loc":                     None,
        "swarmui_loc":                      None,
        "sd_prompt_reader_loc":             None,
        "image_searcher_dir2":              None,
        # Name -> value of the placeholders usable in the paths above
        "path_variables":                   dict,
        # Backend autolaunch. Blank or null means that software is not started.
        "backend_launch_commands":          dict,
        "backend_startup_timeout":          int,
        "log_backend_output":               bool,
        # UI
        "foreground_color":                 None,
        "background_color":                 None,
        "ui_scale_factor":                  float,
        "locale":                           str,
        # Behavior
        "blacklist_prevent_execution":      bool,
        "purge_blacklisted_prompt_history": bool,
        "cache_store_interval_seconds":     int,
        "save_last_prompt":                 bool,
        "delay_after_single_run":           bool,
        "force_delay":                      bool,
        "blacklist_backup_retention_days":  int,
        "debug":                            bool,
        "encrypt_log_file":                 bool,
        "print_settings":                   bool,
        "max_executor_threads":             int,
        "queue_pause_after_failures":       int,
        # Server
        "server_host":                      str,
        "server_port":                      int,
        "server_password":                  str,
        "mcp_server_host":                  str,
        "mcp_server_port":                  int,
        "mcp_server_token":                 str,
        "server_run_max_seconds":           int,
        # Dictionary override
        "override_dictionary_path":         None,
        "override_dictionary_append":       bool,
        "nsfw_urban_dictionary":            bool,
        # Similarity check — clip model name, .pt or .onnx file; blank turns CLIP off
        "clip_model_path":                  None,
        # [[~a,b]] choice sets — image-text model; blank turns the comparison off
        "reference_similarity_model":       None,
        "reference_similarity_prompt_template": str,
        "reference_similarity_device":      str,
        # Image to prompt — VLM backend
        "vlm_repo_id":                      str,
        "vlm_load_in_4bit":                 bool,
        # LLM server
        "llm_enabled":                      bool,
        "llm_backend":                      str,
        "llm_base_url":                     str,
        "llm_model_name":                   str,
        "llm_image_model":                  str,
        "llm_timeout_seconds":              int,
        "llm_supports_vision":              str,
        "llm_thinking_model":               str,
        "llm_image_max_dim":                int,
        "llm_send_images_as_jpeg":          bool,
        "llm_max_concurrent_requests":      int,
        "llm_daily_request_limit":          int,
        "llm_context_length":               int,
        "llm_keep_alive":                   str,
        "llm_thinking_budget_chars":        int,
        "llm_track_prompts_and_responses":  bool,
        "llm_mcp_send_images_to_remote":    bool,
    }

    #: The LLM keys and their defaults. Read as written in config.json, without
    #: coercion: teikr.llm.settings reports a value it cannot use, where
    #: set_values would drop it silently or turn the text "false" into True.
    #: The API key is not among them; it is in the encrypted store.
    LLM_DEFAULTS: dict[str, object] = {
        "llm_enabled":                      False,
        # "ollama", "openai_compatible" (Basalt, llama.cpp, ...) or "anthropic"
        "llm_backend":                      "ollama",
        # Blank: the backend's default address
        "llm_base_url":                     "",
        # Blank: a default with Ollama, else the first model the server lists
        "llm_model_name":                   "",
        # Model for images; blank: the one above
        "llm_image_model":                  "",
        "llm_timeout_seconds":              180,
        # "auto", "true" or "false"
        "llm_supports_vision":              "auto",
        "llm_thinking_model":               "auto",
        "llm_image_max_dim":                1536,
        "llm_send_images_as_jpeg":          False,
        "llm_max_concurrent_requests":      1,
        # Servers on other machines only; 0: no limit
        "llm_daily_request_limit":          0,
        # Ollama only; 0 and blank: the server's defaults
        "llm_context_length":               0,
        "llm_keep_alive":                   "",
        "llm_thinking_budget_chars":        8000,
        # Writes every prompt and response to the cache folder, unencrypted
        "llm_track_prompts_and_responses":  False,
        # Lets MCP clients have images of this machine sent to a server on another
        "llm_mcp_send_images_to_remote":    False,
    }

    #: Keys of config.json whose value is a directory, and those whose value is
    #: a file, validated on load by set_directories and set_filepaths.
    DIRECTORY_KEYS = (
        "models_dir",
        "img_dir",
        "img_temps_dir",
        "ipadapter_dir",
        "comfyui_loc",
        "comfyui_output_dir",
        "sd_webui_loc",
        "forge_loc",
        "sdnext_loc",
        "fooocus_loc",
        "invokeai_loc",
        "swarmui_loc",
        "sd_webui_save_path",
        "forge_save_path",
        "sdnext_save_path",
        "swarmui_save_path",
        "invokeai_save_path",
        "fooocus_save_path",
        "sd_prompt_reader_loc",
        "image_searcher_dir",
        "image_searcher_dir2",
        "interrogator_interrogation_dir",
    )
    FILEPATH_KEYS = (
        "interrogator_initial_questions_file",
        "interrogator_questions_file",
        "interrogator_folder_category_mappings_file",
    )
    #: Values that may be a local path but are not resolved as one: the
    #: placeholders are filled in and nothing else is changed.
    PATH_OR_NAME_KEYS = (
        "clip_model_path",
        "reference_similarity_model",
    )
    #: Built in; path_variables cannot redefine it.
    HOME_PLACEHOLDER = "HOME"

    @staticmethod
    def user_configs_dir() -> str:
        """Directory holding the user's config.json: TEIKR_CONFIGS_DIR if
        set, else the configs folder in the app data dir beside the logs.

        A config.json found in the repo's configs/ folder is moved here on first
        use.
        """
        override = os.environ.get("TEIKR_CONFIGS_DIR")
        if override:
            return override
        configs_dir = str(app_data_dir("configs"))
        if IS_BUILD:
            # The build's resource root holds no user files.
            return configs_dir
        adopt_legacy_file(os.path.join(Config.LEGACY_CONFIGS_DIR, "config.json"),
                          os.path.join(configs_dir, "config.json"))
        return configs_dir

    @staticmethod
    def resolve_config_path():
        """Return the path of the user's config.json, seeding it from the
        shipped example if it does not exist yet.

        Falls back to the example itself only if the seed copy fails.
        """
        config_path = os.path.join(Config.user_configs_dir(), "config.json")
        if not os.path.exists(config_path):
            try:
                shutil.copyfile(Config.EXAMPLE_CONFIG_LOC, config_path)
                logger.info(f"Created {config_path} from the example config.")
            except OSError as e:
                logger.error(f"Failed to create {config_path}: {e}")
                return Config.EXAMPLE_CONFIG_LOC
        return config_path

    def __init__(self):
        self.dict = {}
        self.debug = False
        # Off writes the log file in plaintext (.log) instead of .log.enc.
        self.encrypt_log_file = True
        # Empty until a preference is stored. Translations then use the system language.
        self.locale = None
        self.print_settings = True
        self.foreground_color = None
        self.background_color = None
        self.comfyui_url = None
        self.sd_webui_url = None
        self.sd_webui_save_path = resolve_user_path(".")
        self.forge_url = None
        self.forge_save_path = resolve_user_path(".")
        self.sdnext_url = None
        self.sdnext_save_path = resolve_user_path(".")
        self.swarmui_url = None
        self.swarmui_save_path = resolve_user_path(".")
        self.invokeai_url = None
        self.invokeai_save_path = resolve_user_path(".")
        self.fooocus_url = None
        self.fooocus_save_path = resolve_user_path(".")
        self.concepts_dir = "concepts"
        self.models_dir = ""
        self.img_dir = None
        self.img_temps_dir = None
        self.ipadapter_dir = None
        self.comfyui_loc = None
        # Overrides the default <comfyui_loc>/output. Also what the unnamed-output
        # recovery scans, so an install that writes elsewhere must set it.
        self.comfyui_output_dir = None
        self.sd_webui_loc = None
        # Install directories for the remaining local backends. Only used as the
        # working directory a launch command runs from -- nothing else reads
        # them, so they stay null for anyone not using autolaunch.
        self.forge_loc = None
        self.sdnext_loc = None
        self.fooocus_loc = None
        self.invokeai_loc = None
        self.swarmui_loc = None
        self.sd_prompt_reader_loc = None
        self.image_searcher_dir = None
        self.image_searcher_dir2 = None
        self.blacklist_prevent_execution = False  # Whether blacklisted items should prevent prompt execution
        self.purge_blacklisted_prompt_history = True  # Whether to purge blacklisted prompts from history on cache write
        self.cache_store_interval_seconds = 300  # Periodic cache store interval; 0 or less disables the timer
        self.save_last_prompt = False
        self.delay_after_single_run = True  # Post-run delay when total == 1 (e.g. standalone server requests)
        # Off keeps the delay as a ceiling: the next iteration starts once the
        # previous one has finished. On waits out the full delay either way.
        self.force_delay = False
        self.blacklist_backup_retention_days = 30  # How long a cleared blacklist stays restorable; 0 or less keeps it until discarded

        self.gen_order = ["control_nets", "ip_adapters", "resolutions", "models", "vaes", "loras"]
        self.redo_parameters = ["n_latents", "resolutions", "models", "loras"]
        self.model_presets = []
        self.prompt_presets = []
        self.wildcards = {}

        self.override_dictionary_path = None
        self.override_dictionary_append = True
        # Draw random words from the encrypted Urban Dictionary corpus in NSFW/NSFL modes
        self.nsfw_urban_dictionary = True
        # Blacklist similarity check: a clip package model name (weights are
        # downloaded to ~/.cache/clip on first use), a .pt file, or an .onnx
        # text encoder. Null uses character n-grams instead.
        self.clip_model_path = "ViT-B/32"
        # [[~a,b]] choice sets: a model with text and image encoders in one
        # space (CLIP, SigLIP, MetaCLIP, ...), as a Hugging Face id or local
        # directory (read from the local cache only) or a .pt file for the clip
        # package. The template wraps each option before it is compared with
        # the reference image. Device: "cpu", "cuda" or "auto"; CPU by default
        # because the image backend may be holding the GPU. Separate from
        # clip_model_path, which may name a text-only encoder and drives the
        # blacklist's similarity check.
        self.reference_similarity_model = "openai/clip-vit-base-patch32"
        self.reference_similarity_prompt_template = "a photo of {0}"
        self.reference_similarity_device = "cpu"

        # Image-to-prompt VLM backend. The default is the original LLaVA-1.5
        # weights in the Transformers layout; any repo Transformers can load as
        # a vision-language model works. 4-bit cuts VRAM to roughly a third at
        # some cost to quality, and needs bitsandbytes installed -- off by
        # default so an install without it behaves normally.
        self.vlm_repo_id = "llava-hf/llava-1.5-7b-hf"
        self.vlm_load_in_4bit = False

        for key, default in Config.LLM_DEFAULTS.items():
            setattr(self, key, default)

        self.interrogator_interrogation_dir = None
        self.interrogator_initial_questions_file = None
        self.interrogator_questions_file = None
        self.interrogator_folder_category_mappings_file = None

        self.ui_scale_factor = 1.0
        self.max_executor_threads = 4
        # Failed generations in a row after which the queue is paused, so that
        # a backend refusing every request does not consume the whole queue.
        # A slow or busy machine can fail a few in a row and then recover, so
        # this is the user's to raise. 0 or less never pauses.
        self.queue_pause_after_failures = DEFAULT_PAUSE_AFTER_FAILURES

        # Backends Teikr should start for you, as {SoftwareType name: command}.
        # Each runs as its own OS process from the matching *_loc directory, so
        # backends needing different Python or conda environments coexist. The
        # command goes through a shell, so anything you would type at a prompt
        # works -- including the launcher scripts these backends ship:
        #   {"ComfyUI": "run_nvidia_gpu.bat",
        #    "SDWebUI": "C:\\miniconda3\\envs\\webui\\python.exe launch.py"}
        #
        # There are no built-in defaults: install layouts vary too much for a
        # guessed command to be reliable, and a wrong one fails after a long
        # startup wait rather than immediately. A backend that is already
        # running is left alone, and one absent from this dict is never touched.
        self.backend_launch_commands: dict = {}
        # How long to wait for a launched backend to answer. Generous, because
        # these are slow to start for real reasons -- downloading models,
        # compiling shaders, importing dozens of plugins -- and a first run is
        # slower still. Running out does not kill the backend; it is left to
        # carry on and reported as still starting.
        self.backend_startup_timeout = 600
        # Whether a launched backend's own output is repeated in this app's log.
        # Off by default: a backend prints continuously once it is serving, and
        # interleaving that with the app's own lines makes both harder to read.
        # The output is still drained either way, and is logged at debug level
        # when this is off, so a failed startup stays diagnosable.
        self.log_backend_output = False

        # Overridable so test runs can bind an OS-assigned ephemeral port
        # (TEIKR_SERVER_PORT=0) instead of colliding with a real running
        # app instance's server on the default port.
        _server_port_override = os.environ.get("TEIKR_SERVER_PORT")
        self.server_port = int(_server_port_override) if _server_port_override else 6000
        self.server_password = "<PASSWORD>"
        self.server_host = "localhost"
        # Model Context Protocol front end. Off until a port is set. The token
        # is required for any non-loopback bind: the other server's authkey is
        # a property of its transport and does not carry to HTTP.
        self.mcp_server_host = "localhost"
        self.mcp_server_port = 0
        self.mcp_server_token = ""
        # Ceiling on a server-triggered run's estimated duration. The
        # interactive path asks the user to confirm a long run; a server
        # request has nobody to ask, so an over-size one is refused. 0 = no
        # ceiling, which is the default so existing setups are unaffected.
        self.server_run_max_seconds = 0

        # Cloud backends — all keys live in one subdict loaded from config.json
        self.cloud_backends: dict = {}

        # Name -> value of the {NAME} placeholders in configured paths, so that
        # paths on one drive can be pointed at another by changing one value.
        self.path_variables: dict[str, str] = {}
        self._unknown_placeholders_reported: set[str] = set()

        self.config_path = Config.resolve_config_path()

        try:
            self.dict = json.load(open(self.config_path, "r"))
        except Exception as e:
            logger.error(e)
            logger.warning("Unable to load config. Ensure config.json file settings are correct.")
        self.path_variables = self._valid_path_variables(self.dict.get("path_variables"))
        self._relocate_legacy_app_data_paths()

        self.set_values(int,
                        "max_executor_threads",
                        "queue_pause_after_failures",
                        "cache_store_interval_seconds",
                        "backend_startup_timeout",
                        "blacklist_backup_retention_days",
                        "server_port",
                        "mcp_server_port",
                        "server_run_max_seconds",
        )
        if _server_port_override:
            # The environment wins over config.json, or a test run would bind
            # the real app's port again.
            self.server_port = int(_server_port_override)
        self.set_values(float,
                        "ui_scale_factor",
        )
        self.set_values(bool,
                        "debug",
                        "encrypt_log_file",
                        "print_settings",
                        "save_last_prompt",
                        "override_dictionary_append",
                        "nsfw_urban_dictionary",
                        "blacklist_prevent_execution",
                        "purge_blacklisted_prompt_history",
                        "delay_after_single_run",
                        "force_delay",
                        "vlm_load_in_4bit",
                        "log_backend_output",
        )
        self.set_values(str,
                        "locale",
                        "foreground_color",
                        "background_color",
                        "comfyui_url",
                        "sd_webui_url",
                        "forge_url",
                        "sdnext_url",
                        "swarmui_url",
                        "invokeai_url",
                        "fooocus_url",
                        "server_host",
                        "server_password",
                        "mcp_server_host",
                        "mcp_server_token",
                        "override_dictionary_path",
                        "clip_model_path",
                        "reference_similarity_model",
                        "reference_similarity_prompt_template",
                        "reference_similarity_device",
                        "vlm_repo_id",
        )
        self.set_values(list,
                        "gen_order",
                        "redo_parameters",
                        "model_presets",
                        "prompt_presets",
        )
        self.set_values(dict, 
                        "wildcards",
                        "backend_launch_commands",
        )
        for key in Config.LLM_DEFAULTS:
            if self.dict.get(key) is not None:
                setattr(self, key, self.dict[key])
        self.set_directories(*Config.DIRECTORY_KEYS)
        self.set_filepaths(*Config.FILEPATH_KEYS)

        if self.override_dictionary_path is not None:
            self.set_filepaths("override_dictionary_path")
            logger.info(f"Set override_dictionary_path to: {self.override_dictionary_path}")
        for key in Config.PATH_OR_NAME_KEYS:
            value = getattr(self, key, None)
            if isinstance(value, str):
                setattr(self, key, self.expand_path_variables(value))

        if isinstance(self.dict.get("cloud_backends"), dict):
            self.cloud_backends = self.dict["cloud_backends"]

        self.concepts_dirs = {}
        self.default_concepts_dir = "concepts"
        self.set_concepts_dirs()

        self._apply_logging_settings()
        if self.llm_enabled is True and self.llm_track_prompts_and_responses is True:
            logger.warning(_("llm_track_prompts_and_responses is on: LLM prompts and responses "
                             "are written to the cache folder unencrypted"))

    def _relocate_legacy_app_data_paths(self) -> None:
        """Point configured paths into a former app data folder at the folder in use.

        The Config dialog saves every path field as shown, resolved, so the
        defaults of ``"."`` can be stored as absolute paths into the former
        folder. After the folder has moved they name a folder that is gone, or,
        in a build, the leftover the unpack folders keep alive, which would go
        on receiving output.
        """
        changed = []

        def relocate(key, value):
            if not isinstance(value, str) or not value.strip():
                return value
            expanded = self._expand_config_path(value)
            if not os.path.isabs(expanded):
                return value
            relocated = relocate_legacy_app_data_path(expanded)
            if relocated == expanded:
                return value
            changed.append((key, value, relocated))
            return relocated

        for key in Config.DIRECTORY_KEYS + Config.FILEPATH_KEYS + ("override_dictionary_path", "default_concepts_dir"):
            if key in self.dict:
                self.dict[key] = relocate(key, self.dict[key])
        if isinstance(self.dict.get("concepts_dirs"), list):
            self.dict["concepts_dirs"] = [relocate("concepts_dirs", d) for d in self.dict["concepts_dirs"]]
        cloud = self.dict.get("cloud_backends")
        if isinstance(cloud, dict) and "save_path" in cloud:
            cloud["save_path"] = relocate("cloud_backends.save_path", cloud["save_path"])

        if not changed:
            return
        for key, old, new in changed:
            logger.info(_("Setting {0} pointed into the former app data folder; changed {1} to {2}").format(key, old, new))
        if self.config_path == Config.EXAMPLE_CONFIG_LOC:
            return
        try:
            self.persist()
        except Exception as e:
            logger.warning(_("Could not save the relocated paths to {0}; they are relocated again at the next start: {1}").format(self.config_path, e))

    def _apply_logging_settings(self) -> None:
        # Loggers exist before config.json is read, so these reach them afterwards.
        set_log_file_encryption(self.encrypt_log_file)
        set_logger_level(self.debug)

    def set_concepts_dirs(self):
        concepts = "concepts"
        if not "concepts_dirs" in self.dict:
            self.dict["concepts_dirs"] = [concepts]
        self.concepts_dirs = {}
        concept_dirs_list = self.dict["concepts_dirs"]
        self.concepts_dirs[concepts] = concepts
        for i in range(len(concept_dirs_list)):
            d = concept_dirs_list[i].strip()
            if d == "" or d == concepts:
                continue
            d = self._resolve_concepts_dir(d)
            if d is None:
                raise Exception("Invalid concept directory provided in config!")
            self.concepts_dirs[os.path.basename(d)] = d
        if "default_concepts_dir" in self.dict and self.dict["default_concepts_dir"] not in [None, "", concepts]:
            default_dir = self._resolve_concepts_dir(self.dict["default_concepts_dir"])
            assert default_dir is not None and default_dir!= ""
            self.default_concepts_dir = os.path.basename(default_dir)
            if not self.default_concepts_dir in self.concepts_dirs:
                raise Exception("Invalid default concept directory provided in config, not found in concept dirs list.")
        else:
            self.default_concepts_dir = concepts

    def concepts_dir_name(self, path: str) -> str | None:
        """The ``concepts_dirs`` name of the set at *path*, which may be that
        name or a path saved by another install, or None if none is configured."""
        for name, configured in self.concepts_dirs.items():
            if path in (name, configured):
                return name
        name = os.path.basename(os.path.normpath(path)) if path else None
        return name if name in self.concepts_dirs else None

    def _resolve_concepts_dir(self, value: str):
        """A concepts directory from the configuration. A relative name of a
        bundled concept set (``Konzepte``) is that set, as ``concepts_dir``
        provides it; anything else resolves like any other directory."""
        name = self._expand_config_path(value)
        if not os.path.isabs(name) and os.path.isdir(resource_path(name)):
            return concepts_dir(name)
        return self.validate_and_set_directory(value, override=True)

    def validate_and_set_directory(self, key, override=False):
        loc = key if override else self.dict[key]
        if loc and loc.strip() != "":
            loc = self._normalize_config_path(loc)
            if not os.path.isdir(loc):
                raise Exception(f"Invalid location provided for {key}: {loc}")
            return loc
        return None

    def validate_and_set_filepath(self, key):
        filepath = self.dict[key]
        if filepath and filepath.strip() != "":
            filepath = self._normalize_config_path(filepath)
            if not os.path.isfile(filepath):
                raise Exception(f"Invalid location provided for {key}: {filepath}")
            return filepath
        return None

    @staticmethod
    def _check_path_variables(raw) -> tuple[dict[str, str], list[str]]:
        """The usable entries of a path_variables value, and what is wrong with the rest."""
        if raw is None:
            return {}, []
        if not isinstance(raw, dict):
            return {}, [_("path_variables must map names to paths, not {0!r}").format(raw)]
        valid, problems = {}, []
        for name, value in raw.items():
            if not isinstance(name, str) or not _PATH_PLACEHOLDER.fullmatch("{" + name + "}"):
                problems.append(_("Path variable {0!r}: a name is letters, digits and "
                                  "underscores, and does not start with a digit").format(name))
            elif name == Config.HOME_PLACEHOLDER:
                problems.append(_("Path variable {0}: the name is built in").format(name))
            elif not isinstance(value, str) or not value.strip():
                problems.append(_("Path variable {0}: its value is not a path").format(name))
            else:
                valid[name] = value.strip()
        return valid, problems

    @staticmethod
    def _valid_path_variables(raw) -> dict[str, str]:
        valid, problems = Config._check_path_variables(raw)
        for problem in problems:
            logger.warning(_("Ignoring an entry of path_variables: {0}").format(problem))
        return valid

    def expand_path_variables(self, value: str) -> str:
        """*value* with ``{HOME}`` and each ``{NAME}`` from path_variables filled in.

        A variable's value may itself start with ``{HOME}``. An undefined
        placeholder stays as written and is reported once per name.
        """
        def fill(match):
            name = match.group(1)
            if name == Config.HOME_PLACEHOLDER:
                return os.path.expanduser("~")
            if name in self.path_variables:
                return self.path_variables[name].replace("{HOME}", os.path.expanduser("~"))
            if name not in self._unknown_placeholders_reported:
                self._unknown_placeholders_reported.add(name)
                logger.warning(_("{0} in the configured path {1} is not a defined path variable; "
                                 "add it to path_variables").format(match.group(0), value))
            return match.group(0)
        return _PATH_PLACEHOLDER.sub(fill, value)

    def configured_text(self, key: str) -> str:
        """The value of *key* as written in config.json, placeholders kept.

        What the Config dialog shows for a path, so that saving it keeps the
        placeholders. Falls back to the loaded value for a key not written.
        """
        raw = self.dict.get(key) if isinstance(self.dict, dict) else None
        if isinstance(raw, str):
            return raw
        value = getattr(self, key, None)
        return "" if value is None else str(value)

    def _resolved_value(self, key: str, value):
        """The value a path key is used with, for a value as it is stored."""
        if not isinstance(value, str) or not value.strip():
            return value
        if key in Config.DIRECTORY_KEYS or key in Config.FILEPATH_KEYS or key == "override_dictionary_path":
            return self._normalize_config_path(value)
        if key in Config.PATH_OR_NAME_KEYS:
            return self.expand_path_variables(value)
        return value

    def _expand_config_path(self, path_value: str) -> str:
        """Normalize configured paths across platforms and user input styles."""
        normalized = self.expand_path_variables(path_value.strip())
        # Handle Windows separators in configs used on POSIX machines.
        normalized = normalized.replace("\\", os.sep)
        return os.path.normpath(normalized)

    def _normalize_config_path(self, path_value: str) -> str:
        """A configured path, normalized, with a relative one resolved against
        the app data dir rather than the working directory."""
        return resolve_user_path(self._expand_config_path(path_value))

    def set_directories(self, *directories):
        for directory in directories:
            try:
                setattr(self, directory, self.validate_and_set_directory(directory))
            except Exception as e:
                logger.warning(e)
                continue
            raw = self.dict.get(directory)
            if isinstance(raw, str) and raw.strip() and not os.path.isabs(self._expand_config_path(raw)):
                logger.info(f"{directory} {raw!r} is relative; using {getattr(self, directory)}")
            #    setattr(self, directory, None)
            #    logger.warning(f"Failed to set {directory} from config.json: {e}")

    def set_filepaths(self, *filepaths):
        for filepath in filepaths:
            try:
                setattr(self, filepath, self.validate_and_set_filepath(filepath))
            except Exception as e:
                logger.warning(e)
#                logger.error(e)
#                logger.warning(f"Failed to set {filepath} from config.json file. Ensure the key is set.")

    def set_values(self, type, *names):
        for name in names:
            if type:
                try:
                    raw_value = self.dict[name]
                    # Keep explicit nulls as None instead of coercing to "None".
                    if type is str and raw_value is None:
                        setattr(self, name, None)
                    else:
                        setattr(self, name, type(raw_value))
                except Exception as e:
                    pass
#                    logger.error(e)
#                    logger.warning(f"Failed to set {name} from config.json file. Ensure the value is set and of the correct type.")
            else:
                try:
                    setattr(self, name, self.dict[name])
                except Exception as e:
                    pass
#                    logger.error(e)
#                    logger.warning(f"Failed to set {name} from config.json file. Ensure the key is set.")

    def get(self, key: str, default=None):
        """Safely get a value from config.dict with a default if the key doesn't exist.
        
        Args:
            key: The key to look up in config.dict
            default: The default value to return if the key is not found
            
        Returns:
            The value from config.dict if the key exists, otherwise the default value
        """
        try:
            return self.dict[key]
        except KeyError:
            logger.warning(f"Config key '{key}' not found in config.json, using default value: {default}")
            return default

    def get_comfyui_save_path(self):
        """Get the ComfyUI output directory path.

        ``comfyui_output_dir`` wins when set, for an install whose output is not
        the default ``<comfyui_loc>/output`` -- a symlink elsewhere, or a
        ``--output-directory`` on the ComfyUI command line.
        """
        if self.comfyui_output_dir:
            return self.comfyui_output_dir
        if self.comfyui_loc:
            return os.path.join(self.comfyui_loc, "output")
        return resolve_user_path(".")

    def _build_persisted_config_dict(self) -> dict:
        """Build config dict for serialization, preserving all existing keys."""
        return dict(self.dict) if isinstance(self.dict, dict) else {}

    def apply_and_persist(self, raw: dict[str, object]) -> list[str]:
        """Validate *raw* field values, apply them in-memory, and persist to disk.

        *raw* maps config-key → value, where:
          - bool fields supply a Python ``bool`` directly (e.g. from a checkbox)
          - dict fields supply a ``dict``; a blank start command is stored as null
          - all other fields supply a ``str`` that will be coerced to the
            registered type (see ``DIALOG_FIELDS``)

        Returns a list of validation-error strings.  When the list is non-empty
        nothing has been changed — neither in-memory nor on disk.
        """
        errors: list[str] = []
        typed: dict[str, object] = {}
        for key, value in raw.items():
            if key not in self.DIALOG_FIELDS:
                logger.warning("apply_and_persist: unknown key %r ignored", key)
                continue
            expected = self.DIALOG_FIELDS[key]
            if expected is bool:
                typed[key] = bool(value)
            elif expected is dict:
                if not isinstance(value, dict):
                    errors.append(f"{key}: expected dict, got {type(value).__name__}")
                    continue
                typed[key] = (
                    self._normalize_launch_commands(value)
                    if key == "backend_launch_commands"
                    else value
                )
            elif expected is None:
                s = str(value).strip()
                typed[key] = s if s else None
            elif expected is str:
                typed[key] = str(value).strip()
            else:
                try:
                    typed[key] = expected(str(value).strip())  # type: ignore[call-arg]
                except (ValueError, TypeError):
                    name = getattr(expected, "__name__", str(expected))
                    errors.append(f"{key}: expected {name}, got {str(value)!r}")
        if "path_variables" in typed:
            typed["path_variables"], problems = self._check_path_variables(typed["path_variables"])
            errors.extend(problems)
        if errors:
            return errors
        # First, so that the paths saved with them resolve against the new values.
        if "path_variables" in typed:
            self.path_variables = typed["path_variables"]
            self._unknown_placeholders_reported.clear()
        for key, val in typed.items():
            self.dict[key] = val
            setattr(self, key, self._resolved_value(key, val))
        self.persist()
        self._apply_logging_settings()
        return []

    @staticmethod
    def _normalize_launch_commands(commands: dict) -> dict:
        """Store a blank start command as null so it is not launched."""
        cleaned: dict = {}
        for name, command in commands.items():
            if command is None:
                cleaned[str(name)] = None
                continue
            text = str(command).strip()
            cleaned[str(name)] = text or None
        return cleaned

    def persist(self) -> None:
        """Write current config.dict back to the active config file atomically.

        Uses a write-then-rename swap so a crash mid-write never leaves the
        config file in a partially-written state.
        """
        config_dict = self._build_persisted_config_dict()
        tmp_path = self.config_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, ensure_ascii=False, indent=2)
            with open(tmp_path, "r", encoding="utf-8") as f:
                json.load(f)  # verify readable before replacing original
            os.replace(tmp_path, self.config_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise
        self.dict = config_dict

    def get_cloud_save_path(self) -> str:
        """Return the output directory for cloud-generated images.

        Falls back to ``img_dir`` and then the app data dir if ``cloud_backends.save_path``
        is not configured.
        """
        path = self.cloud_backends.get("save_path")
        if path:
            return self._normalize_config_path(path)
        return self.img_dir or resolve_user_path(".")



config = Config()
