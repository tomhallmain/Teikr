"""
Start the headless app as its own process, with test data of its own, and check its
MCP server as a client would.

Checks what the unit tests cannot: that the SDK's client can use the tools and
resources over HTTP, that a refusal arrives with its reason, that a long LLM request
does not hold up other calls, and that PySide6 stays unloaded. The LLM is a stand-in
inside this script, and no images are generated, so neither a model nor a generation
backend is needed.

The user's data and keyring are not touched, and Teikr can stay open: config, cache,
logs and key backups point into a temporary folder, the keyring is a dictionary in the
server process, and ports and the single-instance lock are the script's own. The server
process checks this before it goes on.

Usage (needs the mcp package from requirements-optional.txt):
  python scripts/check_mcp_server.py
"""

import _thread
import base64
import contextlib
import json
import os
import re
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

TOOLS = {"generate", "generate_batch", "cancel", "revert_to_simple_gen", "run_status",
         "health_check", "improve_prompt", "describe_image"}
RESOURCES = {"teikr://workflow/current": "workflow_type", "teikr://presets/names": "presets",
             "teikr://runs/history": "runs"}
REMOTE_IMAGES_KEY = "llm_mcp_send_images_to_remote"
# Reserved by RFC 2606, so it never resolves.
REMOTE_LLM_URL = "https://llm.invalid/v1"
SLOW = "answer slowly"
START_SECONDS = 180
CALL_SECONDS = 120

failures = []


def check(name, ok, detail=""):
    print(f"{'ok    ' if ok else 'FAILED'} {name} {detail}".rstrip(), flush=True)
    if not ok:
        failures.append(name)


# ---------------------------------------------------------------------------
# The server process
# ---------------------------------------------------------------------------

class MemoryKeyring:
    """Stands in for the OS credential store."""

    def __init__(self):
        self.items = {}

    def get_password(self, service, key):
        return self.items.get((service, key))

    def set_password(self, service, key, value):
        self.items[(service, key)] = value

    def delete_password(self, service, key):
        # The encryptor relies on an error for an absent entry.
        if (service, key) not in self.items:
            raise KeyError(key)
        del self.items[(service, key)]


def serve(scratch):
    """Run app_headless.py on the test data until the file ``stop`` appears."""
    # Before anything that creates a logger, which derives a key.
    import lib.encryptor as encryptor

    encryptor.keyring = MemoryKeyring()

    from lib.logging_setup import app_data_dir
    from teikr.app_paths import cache_dir
    from teikr.config import config
    from teikr.globals import Globals

    inside = os.path.realpath(scratch) + os.sep
    locations = [app_data_dir(), cache_dir(), config.config_path, encryptor.key_store_dir(Globals.SERVICE_NAME),
                 os.environ.get(encryptor.KEY_BACKUP_DIR_ENV_VAR, "")]
    if not all(os.path.realpath(path).startswith(inside) for path in locations):
        sys.exit("Not isolated from the user's data; nothing was started.")

    Globals.SINGLE_INSTANCE_LOCK = "TeikrMcpCheck"
    Globals.LEGACY_SINGLE_INSTANCE_LOCKS = ()

    def stop_when_asked():
        while not os.path.exists(os.path.join(scratch, "stop")):
            time.sleep(0.2)
        # The app ends the process itself, so this is the last chance to report.
        with open(os.path.join(scratch, "report.json"), "w", encoding="utf-8") as f:
            json.dump({"pyside6": "PySide6" in sys.modules}, f)
        _thread.interrupt_main()

    threading.Thread(target=stop_when_asked, daemon=True).start()
    entry_point = os.path.join(ROOT, "app_headless.py")
    sys.argv = [entry_point]
    runpy.run_path(entry_point, run_name="__main__")


# ---------------------------------------------------------------------------
# The LLM stand-in
# ---------------------------------------------------------------------------

class FakeLLM:
    """An OpenAI-compatible server with fixed answers. It copies the marks of a
    prompt, as the instructions ask, and holds back the answer to a SLOW one."""

    def __init__(self):
        self.requests = 0
        self.images = []
        self.slow_arrived = threading.Event()
        self.slow_released = threading.Event()
        llm = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                answer = llm.answer(body["messages"][-1]["content"])
                chunk = {"choices": [{"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}]}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def answer(self, content):
        self.requests += 1
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        images = [part["image_url"]["url"] for part in parts if part.get("type") == "image_url"]
        if images:
            self.images += images
            return "The image shows a red car, blue sky"
        text = " ".join(part.get("text", "") for part in parts)
        if SLOW in text:
            self.slow_arrived.set()
            self.slow_released.wait(CALL_SECONDS)
        return ", ".join(["an improved cat", *sorted(set(re.findall(r"<#\d+>", text)))])

    def close(self):
        self.slow_released.set()
        self._server.shutdown()
        self._server.server_close()


# ---------------------------------------------------------------------------
# Starting and stopping
# ---------------------------------------------------------------------------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_config(scratch, port, llm_settings):
    from tests.valid_config import write_valid_config

    path = write_valid_config(os.path.join(scratch, "configs"), os.path.join(scratch, "locations"))
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data.update(locale="en", mcp_server_host="localhost", mcp_server_port=port, mcp_server_token="",
                backend_launch_commands={}, llm_enabled=True, llm_backend="openai_compatible",
                llm_model_name="check", llm_image_model="")
    data[REMOTE_IMAGES_KEY] = False
    data.update(llm_settings)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def wait_until_listening(process, port):
    deadline = time.monotonic() + START_SECONDS
    while process.poll() is None and time.monotonic() < deadline:
        try:
            socket.create_connection(("localhost", port), timeout=1).close()
            return True
        except OSError:
            time.sleep(0.3)
    return False


@contextlib.contextmanager
def running_server(**llm_settings):
    """Yields the server's MCP address, or None if it did not start."""
    scratch = tempfile.mkdtemp(prefix="teikr_mcp_check_")
    output_path = os.path.join(scratch, "output.txt")
    process = None
    failed_before = len(failures)
    try:
        port = free_port()
        write_config(scratch, port, llm_settings)
        environment = dict(
            os.environ,
            TEIKR_APP_DATA_DIR=os.path.join(scratch, "app_data"),
            TEIKR_CONFIGS_DIR=os.path.join(scratch, "configs"),
            TEIKR_CACHE_DIR=os.path.join(scratch, "cache"),
            TEIKR_KEY_BACKUP_DIR=os.path.join(scratch, "key_backup"),
            TEIKR_SERVER_PORT="0",
            MYPERSONALAPPLICATIONSSERVICELOGS_PASSPHRASE="teikr-mcp-check",
            # In case something asks the keyring package itself.
            PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
            PYTHONIOENCODING="utf-8",
        )
        with open(output_path, "wb") as output:
            process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serve", scratch],
                                       env=environment, stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=subprocess.STDOUT)
        started = wait_until_listening(process, port)
        check("server starts", started)
        yield f"http://localhost:{port}/mcp" if started else None
        if started:
            stop_server(process, scratch)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if len(failures) > failed_before and os.path.exists(output_path):
            with open(output_path, encoding="utf-8", errors="replace") as f:
                print("--- end of the server's output ---\n" + "".join(f.readlines()[-40:]) + "---")
        shutil.rmtree(scratch, ignore_errors=True)


def stop_server(process, scratch):
    with open(os.path.join(scratch, "stop"), "w"):
        pass
    try:
        code = process.wait(60)
    except subprocess.TimeoutExpired:
        code = "still running"
    check("server ends", code == 0, str(code))
    loaded = None
    with contextlib.suppress(OSError, ValueError):
        with open(os.path.join(scratch, "report.json"), encoding="utf-8") as f:
            loaded = json.load(f)["pyside6"]
    check("PySide6 not loaded", loaded is False)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def text_of(items):
    return "\n".join(getattr(item, "text", "") for item in items)


async def call(client, tool, **arguments):
    """(the reply, "") or (None, the error the client is shown)."""
    result = await client.call_tool(tool, arguments)
    text = text_of(result.content)
    if result.is_error:
        return None, text
    return result.structured_content or json.loads(text), ""


async def check_refused(client, name, reason, tool, **arguments):
    _reply, error = await call(client, tool, **arguments)
    check(name, reason in error, "" if reason in error else repr(error or "not refused"))


def check_reply(name, outcome, expected):
    reply, error = outcome
    check(name, reply == expected, "" if reply == expected else repr(error or reply))


async def check_surface(client, scratch, llm):
    listed = {tool.name for tool in (await client.list_tools()).tools}
    check("tools", listed == TOOLS, "" if listed == TOOLS else str(sorted(listed ^ TOOLS)))
    for uri, key in RESOURCES.items():
        content = json.loads(text_of((await client.read_resource(uri)).contents))
        check(f"resource {uri}", key in content)
    status, error = await call(client, "run_status", run_id="none")
    check("run_status", status is not None and status.get("run_state") == "unknown", error)
    await check_refused(client, "an unknown command is refused with its reason", "no_such_command",
                        "generate", command="no_such_command")
    for tool, arguments in (("generate", {"command": "last_settings"}), ("revert_to_simple_gen", {})):
        await check_refused(client, f"{' '.join([tool, *arguments.values()])} needs a window",
                            "no user interface", tool, **arguments)
    await check_refused(client, "improve_prompt says the LLM is off", "switched off",
                        "improve_prompt", prompt="a cat")
    await check_refused(client, "describe_image says the LLM is off", "switched off",
                        "describe_image", image_path=os.path.join(scratch, "image.png"))


async def check_remote_llm(client, scratch, llm):
    await check_refused(client, "no image goes to another machine without permission", REMOTE_IMAGES_KEY,
                        "describe_image", image_path=os.path.join(scratch, "image.png"))


async def check_llm_tools(client, scratch, llm):
    import anyio

    reply, error = await call(client, "improve_prompt", prompt="a cat, $name, (fog:1.2)", wish="more mood")
    prompt = (reply or {}).get("prompt", "")
    check("improve_prompt keeps variables and weights",
          all(part in prompt for part in ("an improved cat", "$name", "(fog:1.2)")), repr(prompt or error))

    image = os.path.join(scratch, "image.png")
    check_reply("describe_image", await call(client, "describe_image", image_path=image, hint="the sky"),
                {"prompt": "a red car, blue sky"})
    sent = base64.b64decode(llm.images[0].partition(",")[2]) if llm.images else b""
    check("the image reached the LLM", sent.startswith((b"\x89PNG", b"\xff\xd8")))

    requests = llm.requests
    text_file = os.path.join(scratch, "text.png")
    with open(text_file, "w", encoding="utf-8") as f:
        f.write("not an image")
    await check_refused(client, "a file that is no image is refused", "text.png",
                        "describe_image", image_path=text_file)
    await check_refused(client, "a relative path is refused", "image.png", "describe_image", image_path="image.png")
    check("neither was sent", llm.requests == requests)

    slow = []

    async def slow_call():
        slow.append(await call(client, "improve_prompt", prompt="a dog", wish=SLOW))

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(slow_call)
        try:
            arrived = await anyio.to_thread.run_sync(llm.slow_arrived.wait, 60)
            status = None
            with anyio.move_on_after(30):
                status, _error = await call(client, "run_status")
            check("other calls are answered during a long one", arrived and status is not None and not slow)
        finally:
            llm.slow_released.set()
    check_reply("the long call still gets its answer", slow[0], {"prompt": "an improved cat"})


async def with_client(url, checks, scratch, llm):
    from mcp import Client

    async with Client(url, read_timeout_seconds=CALL_SECONDS) as client:
        await checks(client, scratch, llm)


def run_checks(title, checks, scratch, llm, **llm_settings):
    import anyio

    print(f"\n{title}", flush=True)
    with running_server(**llm_settings) as url:
        if url is None:
            return
        try:
            anyio.run(with_client, url, checks, scratch, llm)
        except Exception as e:
            while isinstance(e, BaseExceptionGroup):
                e = e.exceptions[0]
            check("the checks run to the end", False, f"{type(e).__name__}: {e}")


def main():
    try:
        from mcp import Client  # noqa: F401
    except ImportError:
        print("The mcp package is missing or too old: python -m pip install -U mcp", file=sys.stderr)
        return 1
    from PIL import Image

    scratch = tempfile.mkdtemp(prefix="teikr_mcp_check_")
    llm = FakeLLM()
    try:
        Image.new("RGB", (40, 20), "red").save(os.path.join(scratch, "image.png"))
        run_checks("Without an LLM", check_surface, scratch, llm, llm_enabled=False)
        run_checks("With an LLM on another machine", check_remote_llm, scratch, llm, llm_base_url=REMOTE_LLM_URL)
        run_checks("With an LLM on this machine", check_llm_tools, scratch, llm, llm_base_url=llm.url)
    finally:
        llm.close()
        shutil.rmtree(scratch, ignore_errors=True)

    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(sys.argv[2])
    else:
        sys.exit(main())
