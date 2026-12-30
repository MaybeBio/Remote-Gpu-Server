"""Run commands inside a persistent remote tmux bash session.

The tmux session keeps one interactive bash alive, so working directory,
exported variables and `conda activate` persist between gpuctl calls.
"""

from __future__ import annotations

import shlex
import subprocess
import time
import uuid
from typing import Callable, Sequence

from .ssh import build_ssh_command


class TmuxError(RuntimeError):
    """Raised when the remote tmux session cannot be created or used."""


class TmuxTimeout(TimeoutError):
    """Raised when a command does not finish within the timeout."""


def _ssh(
    host: str,
    args: Sequence[str],
    runner: Callable[..., subprocess.CompletedProcess],
) -> subprocess.CompletedProcess:
    return runner(
        build_ssh_command(host, args),
        capture_output=True,
        text=True,
    )


def ensure_session(
    host: str,
    session: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> None:
    """Create a detached bash tmux session if it does not exist."""
    res = _ssh(host, ["tmux", "has-session", "-t", f"={session}"], runner)
    if res.returncode == 0:
        return
    res = _ssh(host, ["tmux", "new-session", "-d", "-s", session, "bash"], runner)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise TmuxError(f"failed to create tmux session {session!r}: {err}")


def attach_session(
    host: str,
    session: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Attach interactively to the session (creates it if needed)."""
    ensure_session(host, session, runner=runner)
    result = runner(
        build_ssh_command(
            host, ["tmux", "attach-session", "-t", session], tty=True
        )
    )
    return int(result.returncode)


def build_wrapper_line(
    command: Sequence[str], out_path: str, rc_path: str, shell: bool = False
) -> str:
    """One-line shell text that runs *command*, captures output, and records rc."""
    if shell:
        inner = " ".join(str(part) for part in command)
    else:
        inner = shlex.join(str(part) for part in command)
    # No pipeline: a brace group with redirection runs in the current shell,
    # so cd / export / conda activate persist in the tmux bash.
    return (
        "{ %s; } > %s 2>&1; printf '%%s\\n' \"$?\" > %s"
        % (inner, shlex.quote(out_path), shlex.quote(rc_path))
    )


def run_in_tmux(
    host: str,
    session: str,
    command: Sequence[str],
    timeout: float = 0.0,
    shell: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[int, str]:
    """Send *command* to the persistent bash in *session*; return (rc, output).

    ``timeout=0`` waits indefinitely (local-like). Output is captured via a
    remote temp file (and also teed to the tmux pane) so prompts and escapes
    never pollute it.
    """
    ensure_session(host, session, runner=runner)

    token = uuid.uuid4().hex[:12]
    out_path = f"/tmp/gpuctl_{token}.out"
    rc_path = f"/tmp/gpuctl_{token}.rc"
    line = build_wrapper_line(command, out_path, rc_path, shell=shell)

    res = _ssh(host, ["tmux", "send-keys", "-t", session, "-l", line], runner)
    if res.returncode != 0:
        raise TmuxError(f"tmux send-keys failed: {(res.stderr or '').strip()}")
    res = _ssh(host, ["tmux", "send-keys", "-t", session, "Enter"], runner)
    if res.returncode != 0:
        raise TmuxError(f"tmux send-keys Enter failed: {(res.stderr or '').strip()}")

    deadline = None if timeout <= 0 else clock() + timeout
    while True:
        res = _ssh(host, ["cat", rc_path], runner)
        if res.returncode == 0 and (res.stdout or "").strip():
            try:
                rc = int((res.stdout or "").strip().splitlines()[-1])
            except ValueError:
                rc = 1
            out_res = _ssh(host, ["cat", out_path], runner)
            output = out_res.stdout or ""
            _ssh(host, ["rm", "-f", out_path, rc_path], runner)
            return rc, output
        if deadline is not None and clock() >= deadline:
            raise TmuxTimeout(
                f"command still running in tmux session {session!r} "
                f"(output file {out_path} on {host})"
            )
        sleep(0.2)
