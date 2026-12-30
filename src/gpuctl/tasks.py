"""Detached remote tasks in numbered tmux sessions.

Each task runs in a tmux session named by the caller (default t001, t002, ...)
and writes its full output to ``/tmp/gpuctl/<name>.log`` and its exit code to
``/tmp/gpuctl/<name>.rc`` on the remote host.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import time
from typing import Callable, Sequence

from .ssh import build_ssh_command

TASK_DIR = "/tmp/gpuctl"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class TaskError(RuntimeError):
    """Raised for invalid names or remote tmux failures."""


class TaskTimeout(TimeoutError):
    """Raised when a task does not finish within the timeout."""


def validate_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name) or ".." in name:
        raise TaskError(f"invalid task/session name: {name!r}")
    return name


def log_path(name: str) -> str:
    return f"{TASK_DIR}/{validate_name(name)}.log"


def rc_path(name: str) -> str:
    return f"{TASK_DIR}/{validate_name(name)}.rc"


def _ssh(
    host: str,
    args: Sequence[str],
    runner: Callable[..., subprocess.CompletedProcess],
) -> subprocess.CompletedProcess:
    return runner(build_ssh_command(host, args), capture_output=True, text=True)


def list_task_names(
    host: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[str]:
    """Return known task names from /tmp/gpuctl files and tmux sessions."""
    names: set[str] = set()
    res = _ssh(host, ["ls", "-1", TASK_DIR], runner)
    if res.returncode == 0:
        for line in (res.stdout or "").splitlines():
            line = line.strip()
            for suffix in (".log", ".rc"):
                if line.endswith(suffix):
                    names.add(line[: -len(suffix)])
    res = _ssh(host, ["tmux", "list-sessions", "-F", "#{session_name}"], runner)
    if res.returncode == 0:
        for sess in (res.stdout or "").split():
            if re.fullmatch(r"t\d+", sess):
                names.add(sess)
    return sorted(n for n in names if _NAME_RE.fullmatch(n))


def next_task_name(
    host: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """Pick the next free tNNN name (t001, t002, ...)."""
    highest = 0
    for name in list_task_names(host, runner=runner):
        m = re.fullmatch(r"t(\d+)", name)
        if m:
            highest = max(highest, int(m.group(1)))
    return f"t{highest + 1:03d}"


def session_exists(
    host: str,
    name: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    validate_name(name)
    res = _ssh(host, ["tmux", "has-session", "-t", f"={name}"], runner)
    return res.returncode == 0


def _command_text(command: Sequence[str], shell: bool) -> str:
    if shell:
        return " ".join(str(part) for part in command)
    return shlex.join(str(part) for part in command)


def build_task_script(
    name: str, command: Sequence[str], shell: bool = False
) -> str:
    """Build the one-line script run by the detached tmux session bash."""
    validate_name(name)
    inner = _command_text(command, shell)
    log = shlex.quote(log_path(name))
    rc = shlex.quote(rc_path(name))
    # A subshell isolates `exit` in the user command so the rc is still written.
    return (
        f"mkdir -p {shlex.quote(TASK_DIR)}; "
        f"( {inner} ) > {log} 2>&1; echo $? > {rc}"
    )


def start_task(
    host: str,
    name: str | None,
    command: Sequence[str],
    shell: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """Start *command* detached in tmux session *name*; return the name used."""
    validate_name(name) if name else None
    if not command:
        raise TaskError("no command given")
    if session_exists(host, name, runner=runner):
        raise TaskError(f"tmux session {name!r} already exists")
    script = build_task_script(name, command, shell=shell)
    args = ["tmux", "new-session", "-d", "-s", name, "--", "bash", "-c", script]
    res = _ssh(host, args, runner)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise TaskError(f"failed to start tmux session {name!r}: {err}")
    return name


def read_rc(
    host: str,
    name: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int | None:
    """Return the exit code if /tmp/gpuctl/<name>.rc exists, else None."""
    res = _ssh(host, ["cat", rc_path(name)], runner)
    if res.returncode != 0:
        return None
    raw = (res.stdout or "").strip()
    if not raw:
        return None
    try:
        return int(raw.splitlines()[-1])
    except ValueError:
        return 1


def read_log(
    host: str,
    name: str,
    lines: int = 0,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """Return the task log (all of it, or the last *lines* lines if > 0)."""
    res = _ssh(host, ["cat", log_path(name)], runner)
    if res.returncode != 0:
        raise TaskError(f"no log for task {name!r}")
    text = res.stdout or ""
    if lines and lines > 0:
        return "".join(text.splitlines(keepends=True)[-lines:])
    return text


def task_status(
    host: str,
    name: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict:
    """Describe a task: state ('finished'|'running'|'unknown'), rc, log size."""
    validate_name(name)
    rc = read_rc(host, name, runner=runner)
    running = session_exists(host, name, runner=runner)
    res = _ssh(host, ["wc", "-c", log_path(name)], runner)
    log_bytes = None
    if res.returncode == 0 and (res.stdout or "").strip():
        try:
            log_bytes = int((res.stdout or "").split()[0])
        except (ValueError, IndexError):
            log_bytes = None
    if rc is not None:
        state = "finished"
    elif running:
        state = "running"
    else:
        state = "unknown"
    return {
        "name": name,
        "state": state,
        "rc": rc,
        "running": running,
        "log": log_path(name),
        "rc_file": rc_path(name),
        "log_bytes": log_bytes,
    }


def format_status(info: dict) -> str:
    state = info["state"]
    if state == "finished":
        line = f"{info['name']}: finished rc={info['rc']}"
    elif state == "running":
        line = f"{info['name']}: running"
    else:
        line = f"{info['name']}: unknown (no session, no rc file)"
    size = info.get("log_bytes")
    extra = f" log={info['log']}" + (f" ({size} bytes)" if size is not None else "")
    return line + extra


def wait_task(
    host: str,
    name: str,
    timeout: float = 0.0,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Block until /tmp/gpuctl/<name>.rc appears; return its exit code."""
    validate_name(name)
    deadline = None if timeout <= 0 else clock() + timeout
    while True:
        rc = read_rc(host, name, runner=runner)
        if rc is not None:
            return rc
        if deadline is not None and clock() >= deadline:
            raise TaskTimeout(f"task {name!r} not finished within {timeout}s")
        sleep(0.5)


def follow_task(
    host: str,
    name: str,
    timeout: float = 0.0,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    write: Callable[[str], None] = lambda s: print(s, end="", flush=True),
) -> int:
    """Stream the task log until rc appears; return the task exit code."""
    validate_name(name)
    deadline = None if timeout <= 0 else clock() + timeout
    printed = 0
    while True:
        res = _ssh(host, ["cat", log_path(name)], runner)
        if res.returncode == 0:
            text = res.stdout or ""
            if len(text) > printed:
                write(text[printed:])
                printed = len(text)
        rc = read_rc(host, name, runner=runner)
        if rc is not None:
            res = _ssh(host, ["cat", log_path(name)], runner)
            if res.returncode == 0:
                text = res.stdout or ""
                if len(text) > printed:
                    write(text[printed:])
            return rc
        if deadline is not None and clock() >= deadline:
            raise TaskTimeout(f"task {name!r} not finished within {timeout}s")
        sleep(0.3)
