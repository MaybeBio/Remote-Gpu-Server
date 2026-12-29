"""Build and run ssh invocations that pass argv through unchanged."""

from __future__ import annotations

import os
import shlex
import subprocess
from typing import Callable, Sequence

SSH_OPTIONS = (
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath={control_path}",
    "-o", "ControlPersist=10m",
)


def default_control_path() -> str:
    return os.path.expanduser("~/.ssh/cm-%r@%h:%p")


def build_ssh_command(
    host: str,
    command: Sequence[str] | None = None,
    tty: bool = False,
    control_path: str | None = None,
) -> list[str]:
    """Return the ssh argv for running *command* on *host*.

    With no command, opens an interactive login shell. The remote command is
    rendered with ``shlex.join`` so the remote shell receives the exact argv
    the user typed locally, without needing manual quoting.
    """
    cpath = control_path or default_control_path()
    cmd: list[str] = ["ssh"]
    for opt in SSH_OPTIONS:
        cmd.append(opt.format(control_path=cpath))
    if tty:
        cmd.append("-t")
    cmd.append(host)
    if command:
        cmd.append(shlex.join(str(part) for part in command))
    return cmd


def run_remote(
    host: str,
    command: Sequence[str] | None = None,
    tty: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Run the command over ssh with inherited stdio; return the ssh exit code."""
    result = runner(build_ssh_command(host, command, tty=tty))
    return int(result.returncode)
