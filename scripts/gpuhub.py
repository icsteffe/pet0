r"""Run GPU-heavy work on GPUHub (the HSLU JupyterHub with the A16) from a local shell.

    python -m scripts.gpuhub status
    python -m scripts.gpuhub sync [--env] [--full]
    python -m scripts.gpuhub run -- uv run python -m sunnynui.experiments.run -c configs/b01.yaml
    python -m scripts.gpuhub run "nvidia-smi && uv run python -m sunnynui.experiments.run ..."
    python -m scripts.gpuhub jobs
    python -m scripts.gpuhub logs <job> -f
    python -m scripts.gpuhub kill <job>
    python -m scripts.gpuhub pull outputs/runs
    python -m scripts.gpuhub push data/raw/personal
    python -m scripts.gpuhub exec "pip install --user uv"

Development stays local. ``run`` syncs the working tree (git-tracked and untracked,
not ignored, files, so uncommitted changes go along) to ``pets0/code`` on the server
and starts the command there as a detached job: it keeps running when the local
shell, the terminal or the browser closes, and only stops with the server itself.
Ctrl-C while following a job stops the following, not the job.

Ported from the SAC0 project. The repo maps to ``pets0/code`` on the server
(``GPUHUB_REMOTE`` renames ``pets0``), so ``data/raw/personal`` pushes to
``pets0/code/data/raw/personal``. ``pets0/env.sh`` on the server, if present, is
sourced before each job. ``~/.local/bin`` is on the PATH, where ``pip install
--user uv`` puts uv.

The token comes from ``GPUHUB_TOKEN`` or ``gpuhub_token`` in the ``.env`` at the
repo root; create one at ``<hub>/hub/token``. The JupyterHub server has to be
running, started in the browser or with ``start``.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO
URL = os.environ.get("GPUHUB_URL", "https://gpuhub.labservices.ch")
# Relative to the Jupyter server's root directory, which is also where a new
# terminal starts, so the same relative paths work in the API and in the shell.
REMOTE = os.environ.get("GPUHUB_REMOTE", "pets0")
JOBS = f"{REMOTE}/jobs"
# The contents API refuses hidden paths, so dotfiles are uploaded here under plain
# names and moved into place from a terminal.
STAGING = f"{REMOTE}/gpuhub-staging"
MANIFEST = REPO / ".gpuhub" / "manifest.json"
CHUNK = 8 * 1024 * 1024
# -v, or GPUHUB_VERBOSE=1: every request and the raw terminal output on stderr.
VERBOSE = bool(os.environ.get("GPUHUB_VERBOSE"))
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")


class HubError(RuntimeError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def remote_path(local, workspace=WORKSPACE):
    """Map a local path under the repo to its place under ``pets0/code/``."""
    try:
        rel = Path(local).resolve().relative_to(Path(workspace).resolve())
    except ValueError:
        raise HubError(f"{local} is outside the repo {workspace}") from None
    return "/".join([REMOTE, "code", *rel.parts])


def plan_sync(current, manifest):
    """Files to upload and remote files to delete, from path -> hash maps."""
    upload = sorted(p for p, h in current.items() if manifest.get(p) != h)
    delete = sorted(p for p in manifest if p not in current)
    return upload, delete


def is_hidden(path):
    return any(part.startswith(".") for part in path.split("/"))


def move_script(moves, removes):
    """Shell lines that put staged files in place and remove hidden ones."""
    lines = ["set -e"]
    for staged, target in moves:
        parent = shlex.quote(target.rsplit("/", 1)[0])
        lines.append(f"mkdir -p {parent} && mv -f {shlex.quote(staged)} {shlex.quote(target)}")
    lines += [f"rm -f {shlex.quote(r)}" for r in removes]
    return "\n".join(lines) + "\n"


def job_name(argv, now=None):
    """A sortable job id naming the module or script it runs."""
    words = shlex.split(argv[0]) if len(argv) == 1 else list(argv)
    if "-m" in words[:-1]:
        label = words[words.index("-m") + 1].rsplit(".", 1)[-1]
    else:
        script = next((w for w in words if w.endswith(".py")), None)
        label = Path(script).stem if script else Path(words[0]).name if words else ""
    label = re.sub(r"\W+", "_", label) or "job"
    return f"{time.strftime('%Y%m%d-%H%M%S', now or time.localtime())}-{label}"


def shell_command(argv):
    """One argument is a shell line (pipes, ``&&``), several are quoted words."""
    return argv[0] if len(argv) == 1 else shlex.join(argv)


def job_script(job, command, server_started=None):
    # eval, not the bare line: a syntax error in the command, such as a stray
    # "<token>", would otherwise abort the whole script before it records the exit
    # code, and the job would show as running forever.
    deadline = ""
    if server_started:
        started = datetime.fromisoformat(server_started.replace("Z", "+00:00"))
        if started.tzinfo is None:
            raise HubError("GPUHub returned a server start time without timezone")
        end = (started + timedelta(hours=24)).isoformat()
        deadline = f"export GPUHUB_SERVER_DEADLINE={shlex.quote(end)}\n"
    return f"""#!/bin/bash
# {job}, started by scripts/gpuhub.py
ROOT="$1"
JOB="$ROOT/{JOBS}/{job}"
echo "$$" > "$JOB/pid"
cd "$ROOT/{REMOTE}/code" || exit 1
export PYTHONPATH="$PWD/src:$PWD" PYTHONUNBUFFERED=1 PETS_PLACE=gpuhub
export PATH="$HOME/.local/bin:$PATH"
# The machine has 128 cores, the job a quota of a few. nproc honours the quota, the
# thread pools of torch, OpenMP and BLAS do not, and oversubscribe it badly.
THREADS="${{OMP_NUM_THREADS:-$(nproc)}}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \\
  OPENBLAS_NUM_THREADS="$THREADS" NUMEXPR_MAX_THREADS="$THREADS"
[ -f "$ROOT/{REMOTE}/env.sh" ] && source "$ROOT/{REMOTE}/env.sh"
{deadline}\
echo "[gpuhub] $(date -Is) $(hostname)" \\
  "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
eval {shlex.quote(command)}
code=$?
echo "[gpuhub] $(date -Is) exit $code"
echo "$code" > "$JOB/exit"
"""


def say(*parts):
    """Progress on stderr, so job output on stdout stays clean."""
    print("[gpuhub]", *parts, file=sys.stderr, flush=True)


def debug(*parts):
    if VERBOSE:
        say(*parts)


def shell_line(command):
    """The typed line: markers around the command, run in a subshell.

    The subshell keeps a trailing ``&`` or a failing ``cd`` from breaking the line,
    so the closing marker always comes.
    """
    return f"echo PETS0_BEGIN; ( {command} ); echo PETS0_DONE_$?\n"


def clean(text):
    return ANSI.sub("", text).replace("\r", "")


def shell_output(text, begin="PETS0_BEGIN", done=r"PETS0_DONE_(\d+)"):
    """Command output and exit code from a terminal transcript, or None if unfinished.

    The terminal echoes the typed line as well, which contains the markers too, but
    only the real output has them alone on a line, with a digit after DONE.
    """
    lines = clean(text).split("\n")
    end = next((i for i, line in enumerate(lines) if re.fullmatch(done, line.strip())), None)
    if end is None:
        return None
    start = max((i for i in range(end) if lines[i].strip() == begin), default=-1)
    code = int(re.fullmatch(done, lines[end].strip()).group(1))
    return "\n".join(lines[start + 1 : end]), code


def digest(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def local_files():
    """Git-tracked and untracked, not ignored, files of the repo that exist on disk."""
    out = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=REPO,
        capture_output=True,
        check=True,
    ).stdout.decode()
    return sorted(p for p in out.split("\0") if p and (REPO / p).is_file())


COMMIT_FILE = ".sync-commit"


def local_commit():
    """Short HEAD of the local repo, marked when tracked files have changes."""
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not head:
        return "unknown"
    return f"{head} with changes" if dirty else head


def token():
    from dotenv import dotenv_values

    tok = os.environ.get("GPUHUB_TOKEN") or dotenv_values(REPO / ".env").get("gpuhub_token")
    if not tok:
        sys.exit(
            "No GPUHub token: set GPUHUB_TOKEN or add gpuhub_token=... to"
            f" {REPO / '.env'}"
            f" (create one at {URL}/hub/token)"
        )
    return tok


class Hub:
    """The JupyterHub API, and the contents and terminal API of the user's server."""

    def __init__(self, url, tok, *, timeout=120, keepalive=20):
        import httpx

        self.url = url.rstrip("/")
        self.auth = f"token {tok}"

        def log_response(r):
            debug(f"{r.request.method} {r.request.url.path} -> {r.status_code}")

        self.http = httpx.Client(
            base_url=self.url,
            headers={"Authorization": self.auth},
            timeout=timeout,
            limits=httpx.Limits(max_keepalive_connections=keepalive),
            event_hooks={"response": [log_response]},
        )
        self._user = None

    def user(self, refresh=False):
        if self._user is None or refresh:
            r = self.request("GET", "/hub/api/user")
            if r.status_code in (401, 403):
                raise HubError("GPUHub rejected the token, create a new one", r.status_code)
            r.raise_for_status()
            self._user = r.json()
        return self._user

    @property
    def prefix(self):
        return f"/user/{quote(self.user()['name'])}"

    def request(self, method, url, attempts=4, **kw):
        """A request, with reads retried over dropped connections and gateway errors.

        The proxy in front of GPUHub drops a connection now and then, more often
        while the server is busy. Only reads and deletes are retried: a chunked
        upload appends, so repeating one would corrupt the file.
        """
        import httpx

        retry = method in ("GET", "HEAD", "DELETE")
        for attempt in range(1, attempts + 1):
            try:
                r = self.http.request(method, url, **kw)
            except httpx.TransportError as e:
                if not retry or attempt == attempts:
                    raise
                problem = f"{type(e).__name__}: {e}"
            else:
                if not (retry and r.status_code in (502, 504)) or attempt == attempts:
                    return r
                problem = f"gateway error {r.status_code}"
            wait = 2**attempt
            say(f"{problem}, retrying in {wait}s ({attempt}/{attempts - 1})")
            time.sleep(wait)

    def api(self, method, path, ok=(), **kw):
        r = self.request(method, f"{self.prefix}/api/{path}", **kw)
        if r.status_code in ok:
            return r
        if r.is_redirect or r.status_code in (424, 503):
            raise HubError("the GPUHub server is not running, start it first", r.status_code)
        if r.status_code >= 400:
            raise HubError(f"{method} {path}: {r.status_code} {r.text[:300]}", r.status_code)
        return r

    def contents(self, path):
        return f"contents/{quote(path)}"

    def mkdir(self, path):
        self.api("PUT", self.contents(path), json={"type": "directory"})

    def upload(self, local, remote):
        data = Path(local).read_bytes()
        chunks = [data[i : i + CHUNK] for i in range(0, len(data), CHUNK)] or [b""]
        for i, part in enumerate(chunks, 1):
            body = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(part).decode(),
            }
            if len(chunks) > 1:
                # Jupyter's chunked save: 1 creates the file, -1 is the last chunk.
                body["chunk"] = -1 if i == len(chunks) else i
            self.api("PUT", self.contents(remote), json=body)

    def put_text(self, remote, text):
        body = {"type": "file", "format": "text", "content": text}
        self.api("PUT", self.contents(remote), json=body)

    def delete(self, remote):
        self.api("DELETE", self.contents(remote), ok=(404,))

    def stat(self, remote, content=False):
        params = {"content": int(content)}
        r = self.api("GET", self.contents(remote), ok=(404,), params=params)
        return None if r.status_code == 404 else r.json()

    def read(self, remote):
        """Raw bytes of a remote file, None if it does not exist."""
        r = self.request("GET", f"{self.prefix}/files/{quote(remote)}")
        if r.status_code == 404:
            return None
        if r.is_redirect:
            raise HubError("the GPUHub server is not running, start it first", 503)
        r.raise_for_status()
        return r.content

    def download(self, remote, target):
        """Fetch bounded byte ranges and publish only a complete local file."""
        node = self.stat(remote)
        if node is None or node["type"] != "file":
            raise HubError(f"{remote} is not a remote file")
        # Contents metadata reports the link's own byte length for last.ckpt.
        # The file endpoint follows it; HEAD gives the actual checkpoint size.
        file_url = f"{self.prefix}/files/{quote(remote)}"
        head = self.request("HEAD", file_url)
        if head.is_redirect:
            raise HubError("the GPUHub server is not running, start it first")
        head.raise_for_status()
        size = int(head.headers["Content-Length"])
        target = Path(target)
        partial = target.with_name(f".{target.name}.gpuhub-part")
        try:
            with partial.open("wb") as stream:
                for start in range(0, size, CHUNK):
                    end = min(start + CHUNK, size) - 1
                    r = self.request(
                        "GET",
                        file_url,
                        headers={"Range": f"bytes={start}-{end}"},
                    )
                    if r.is_redirect:
                        raise HubError("the GPUHub server is not running, start it first")
                    r.raise_for_status()
                    expected_range = f"bytes {start}-{end}/{size}"
                    valid_range = (
                        r.status_code == 206 and r.headers.get("Content-Range") == expected_range
                    )
                    whole_file = start == 0 and end + 1 == size and r.status_code == 200
                    if not (valid_range or whole_file) or len(r.content) != end - start + 1:
                        raise HubError(f"invalid download range for {remote}: {start}-{end}")
                    stream.write(r.content)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)

    def walk(self, remote):
        """All files below a remote directory, or the path itself if it is a file."""
        # Listing a file with content=True embeds its entire base64 payload.
        # Read metadata first; directory contents contain only child metadata.
        node = self.stat(remote)
        if node is None:
            raise HubError(f"{remote} does not exist on GPUHub")
        if node["type"] != "directory":
            return [remote]
        node = self.stat(remote, content=True)
        files = []
        for child in node["content"]:
            if child["type"] == "directory":
                files += self.walk(child["path"])
            else:
                files.append(child["path"])
        return files

    def shell(self, command, timeout=120):
        """Type a command into a fresh terminal and return its output and exit code."""
        import websocket

        name = self.api("POST", "terminals").json()["name"]
        ws_url = re.sub(r"^http", "ws", self.url) + f"{self.prefix}/terminals/websocket/{name}"
        debug(f"terminal {name}: {command}")
        ws = websocket.create_connection(
            ws_url, header=[f"Authorization: {self.auth}"], timeout=timeout
        )
        transcript = ""
        try:
            ws.send(json.dumps(["stdin", shell_line(command)]))
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    kind, *payload = json.loads(ws.recv())
                except websocket.WebSocketTimeoutException:
                    break
                if kind == "stdout":
                    transcript += payload[0]
                    if VERBOSE:
                        sys.stderr.write(clean(payload[0]))
                    result = shell_output(transcript)
                    if result is not None:
                        return result
                elif kind == "disconnect":
                    break
            tail = clean(transcript).strip()[-800:] or "(no output)"
            raise HubError(f"no result from the terminal within {timeout}s:\n{tail}")
        finally:
            ws.close()
            self.api("DELETE", f"terminals/{name}", ok=(404,))


def load_manifest():
    try:
        return json.loads(MANIFEST.read_text())
    except (OSError, ValueError):
        return {}


def save_manifest(manifest):
    MANIFEST.parent.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True))


def ensure_dirs(hub, remotes, known=None):
    known = set() if known is None else known
    for remote in remotes:
        parts = remote.split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            d = "/".join(parts[:depth])
            if d not in known:
                hub.mkdir(d)
                known.add(d)
    return known


class Uploader:
    """Uploads that also handle hidden paths, which wait for ``finish``."""

    def __init__(self, hub):
        self.hub, self.known, self.moves, self.removes = hub, set(), [], []

    def _target(self, remote):
        if not is_hidden(remote):
            ensure_dirs(self.hub, [remote], self.known)
            return remote
        staged = f"{STAGING}/{len(self.moves)}"
        ensure_dirs(self.hub, [staged], self.known)
        self.moves.append((staged, remote))
        return staged

    def upload(self, local, remote):
        self.hub.upload(local, self._target(remote))

    def put_text(self, remote, text):
        self.hub.put_text(self._target(remote), text)

    def delete(self, remote):
        if is_hidden(remote):
            self.removes.append(remote)
        else:
            self.hub.delete(remote)

    def finish(self):
        if not self.moves and not self.removes:
            return
        self.hub.put_text(f"{STAGING}/apply.sh", move_script(self.moves, self.removes))
        out, code = self.hub.shell(f"bash {STAGING}/apply.sh && rm -rf {STAGING}")
        if code:
            raise HubError(f"moving hidden files into place failed: {out.strip()}")
        self.moves, self.removes = [], []


def sync(hub, full=False, env=False):
    """Mirror the repo to ``pets0/code``, uploading only what changed since last time."""
    files = local_files()
    current = {p: digest(REPO / p) for p in files}
    manifest = {} if full else load_manifest()
    upload, delete = plan_sync(current, manifest)
    code = remote_path(REPO)
    up = Uploader(hub)
    # Hidden files only count as synced once they are moved into place.
    pending = {}
    try:
        for i, p in enumerate(upload, 1):
            up.upload(REPO / p, f"{code}/{p}")
            (pending if is_hidden(p) else manifest)[p] = current[p]
            print(f"\r[sync] {i}/{len(upload)} {p[-60:]:<60}", end="", flush=True)
        for p in delete:
            up.delete(f"{code}/{p}")
            if not is_hidden(p):
                manifest.pop(p, None)
        # The server copy has no .git, so the commit it was synced from goes along.
        up.put_text(f"{code}/{COMMIT_FILE}", local_commit() + "\n")
        # Not in git, so not in the file list, but the server should run with the
        # same devices; it holds no secrets.
        if (REPO / ".userenv").is_file():
            up.put_text(f"{code}/.userenv", (REPO / ".userenv").read_text())
        if env:
            # The W&B key goes along, the GPUHub token stays local.
            lines = (REPO / ".env").read_text().splitlines()
            kept = [line for line in lines if not line.lower().startswith("gpuhub")]
            up.put_text(f"{code}/.env", "\n".join(kept) + "\n")
        up.finish()
        manifest.update(pending)
        for p in delete:
            manifest.pop(p, None)
    finally:
        save_manifest(manifest)
    print(f"\r[sync] {len(upload)} uploaded, {len(delete)} deleted, {len(files)} files")
    if env:
        print("[sync] .env uploaded without gpuhub_* entries")


def follow(hub, job, poll=3.0, quiet=30.0, outage=600.0):
    """Print a job's log as it grows, until the job writes its exit code.

    A heartbeat every ``quiet`` seconds without new output shows the job is alive
    and the connection is not stuck. Losing the connection does not stop the job,
    so following waits up to ``outage`` seconds for GPUHub to answer again.
    """
    import httpx

    seen, started, last = 0, time.monotonic(), time.monotonic()
    lost = None
    say(f"following {job} (Ctrl-C stops following, not the job)")
    try:
        while True:
            try:
                log = hub.read(f"{JOBS}/{job}/log") or b""
                exit_code = hub.read(f"{JOBS}/{job}/exit")
            except httpx.TransportError as e:
                lost = lost or time.monotonic()
                if time.monotonic() - lost > outage:
                    say(f"GPUHub unreachable for {int(outage)}s ({e}), the job is")
                    say(f"not affected, follow again with: logs {job} -f")
                    return None
                say(f"connection lost ({type(e).__name__}), still trying")
                time.sleep(15)
                continue
            if lost:
                say(f"connection back after {int(time.monotonic() - lost)}s")
                lost = None
            if len(log) > seen:
                sys.stdout.write(log[seen:].decode(errors="replace"))
                sys.stdout.flush()
                seen, last = len(log), time.monotonic()
            if exit_code is not None:
                log = hub.read(f"{JOBS}/{job}/log") or b""
                sys.stdout.write(log[seen:].decode(errors="replace"))
                code = exit_code.decode().strip()
                say(f"{job} finished: exit {code}")
                return code
            if time.monotonic() - last > quiet:
                elapsed = int(time.monotonic() - started)
                say(f"{job} running {elapsed}s, no new output for {int(quiet)}s")
                last = time.monotonic()
            time.sleep(poll)
    except KeyboardInterrupt:
        print(f"\n[gpuhub] still running, follow again with: logs {job} -f")
        return None


def run(hub, argv, no_sync=False, detach=False):
    if not no_sync:
        say("syncing code")
        sync(hub)
    job = job_name(argv)
    command = shell_command(argv)
    script = f"{JOBS}/{job}/job.sh"
    ensure_dirs(hub, [script])
    server = (hub.user().get("servers") or {}).get("", {})
    hub.put_text(script, job_script(job, command, server.get("started")))
    log = f"{JOBS}/{job}/log"
    say(f"launching {job}: {command}")
    hub.shell(f'setsid nohup bash {script} "$PWD" > {log} 2>&1 < /dev/null &')
    for _ in range(15):
        if hub.read(f"{JOBS}/{job}/pid") is not None:
            break
        time.sleep(1)
    else:
        out = (hub.read(log) or b"").decode(errors="replace").strip()
        raise HubError(f"{job} did not start. Log:\n{out or '(empty)'}")
    say(f"started {job}")
    if detach:
        return 0
    code = follow(hub, job)
    return 0 if code in (None, "0") else 1


def jobs(hub, limit=15):
    node = hub.stat(JOBS, content=True)
    names = sorted(c["name"] for c in (node or {}).get("content", []))[-limit:]
    for name in names:
        code = hub.read(f"{JOBS}/{name}/exit")
        state = "running" if code is None else f"exit {code.decode().strip()}"
        print(f"{name:<50} {state}")
    if not names:
        print("no jobs yet")


def kill(hub, job):
    pid_file, exit_file = f"{JOBS}/{job}/pid", f"{JOBS}/{job}/exit"
    # setsid made the job a session and process group leader: kill the whole group.
    out, code = hub.shell(f"kill -TERM -- -$(cat {pid_file}) && echo killed > {exit_file}")
    print(out.strip() or ("killed" if code == 0 else f"kill failed ({code})"))


def pull(hub, local):
    remote = remote_path(local)
    files = hub.walk(remote)
    for i, f in enumerate(files, 1):
        target = WORKSPACE / Path(*f.split("/")[2:])
        target.parent.mkdir(parents=True, exist_ok=True)
        hub.download(f, target)
        print(f"\r[pull] {i}/{len(files)} {f[-60:]:<60}", end="", flush=True)
    print(f"\r[pull] {len(files)} files into {Path(local).resolve()}")


def push(hub, local):
    local = Path(local).resolve()
    files = [local] if local.is_file() else sorted(p for p in local.rglob("*") if p.is_file())
    up = Uploader(hub)
    remote_root = remote_path(local)
    for i, f in enumerate(files, 1):
        # Check the resolved source, but preserve its place in the uploaded tree.
        # Smoke datasets link to full-data images; those belong in the subset.
        remote_path(f)
        remote = "/".join((remote_root, *f.relative_to(local).parts))
        up.upload(f, remote)
        print(f"\r[push] {i}/{len(files)} {remote[-60:]:<60}", end="", flush=True)
    up.finish()
    print(f"\r[push] {len(files)} files to {remote_root}")


def status(hub):
    user = hub.user(refresh=True)
    server = (user.get("servers") or {}).get("", {})
    running = bool(user.get("server")) or server.get("ready")
    print(f"user    {user['name']}")
    print(f"server  {'running' if running else 'stopped'}")
    if running:
        out, _ = hub.shell(
            "nvidia-smi --query-gpu=name,memory.used,memory.total,"
            "utilization.gpu --format=csv,noheader"
        )
        print(f"gpu     {out.strip() or 'none visible'}")


def start(hub, options, timeout=300):
    name = quote(hub.user()["name"])
    r = hub.http.post(f"/hub/api/users/{name}/server", json=options)
    if r.status_code >= 400:
        raise HubError(f"start failed: {r.status_code} {r.text[:300]}")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if hub.user(refresh=True).get("server"):
            print("[gpuhub] server running")
            return
        time.sleep(5)
    raise HubError("server did not come up, check the spawn page in the browser")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-v", "--verbose", action="store_true", help="log requests and terminal output")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="server state and GPU")
    p = sub.add_parser("start", help="start the JupyterHub server")
    p.add_argument("--options", default="{}", help="spawner options as JSON")
    p = sub.add_parser("sync", help="mirror the repo to pets0/code")
    p.add_argument("--full", action="store_true", help="re-upload everything")
    p.add_argument("--env", action="store_true", help="upload .env (W&B key)")
    p = sub.add_parser("run", help="sync and start a detached job")
    p.add_argument("--no-sync", action="store_true")
    p.add_argument("-d", "--detach", action="store_true", help="do not follow the log")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("exec", help="run a short command and wait for it")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.add_argument("--timeout", type=int, default=600)
    sub.add_parser("jobs", help="recent jobs and their state")
    p = sub.add_parser("logs", help="print a job's log")
    p.add_argument("job")
    p.add_argument("-f", "--follow", action="store_true")
    p = sub.add_parser("kill", help="stop a job")
    p.add_argument("job")
    p = sub.add_parser("pull", help="download a file or directory")
    p.add_argument("path")
    p = sub.add_parser("push", help="upload a file or directory")
    p.add_argument("path")
    args = ap.parse_args()
    # Job logs carry progress bars and emoji. A Windows console in cp1252 cannot
    # print them, and following a log would crash on the first one.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    global VERBOSE
    VERBOSE = VERBOSE or args.verbose

    command = getattr(args, "command", None)
    if command and command[0] == "--":
        command = command[1:]
    if args.cmd in ("run", "exec") and not command:
        ap.error(f"{args.cmd} needs a command")

    import httpx

    hub = Hub(URL, token())
    try:
        if args.cmd == "status":
            status(hub)
        elif args.cmd == "start":
            start(hub, json.loads(args.options))
        elif args.cmd == "sync":
            sync(hub, full=args.full, env=args.env)
        elif args.cmd == "run":
            return run(hub, command, no_sync=args.no_sync, detach=args.detach)
        elif args.cmd == "exec":
            out, code = hub.shell(shell_command(command), timeout=args.timeout)
            print(out)
            return code
        elif args.cmd == "jobs":
            jobs(hub)
        elif args.cmd == "logs":
            if args.follow:
                follow(hub, args.job)
            else:
                log = hub.read(f"{JOBS}/{args.job}/log") or b""
                sys.stdout.write(log.decode(errors="replace"))
        elif args.cmd == "kill":
            kill(hub, args.job)
        elif args.cmd == "pull":
            pull(hub, args.path)
        elif args.cmd == "push":
            push(hub, args.path)
    except HubError as e:
        sys.exit(f"[gpuhub] {e}")
    except httpx.TransportError as e:
        sys.exit(
            f"[gpuhub] connection to GPUHub failed: {type(e).__name__}: {e}\n"
            "[gpuhub] running jobs are not affected, check them with: jobs"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
