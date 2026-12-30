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
    shell: bool = False,
) -> list[str]:
    """Return the ssh argv for running *command* on *host*.

    With no command, opens an interactive login shell. By default the remote
    command is rendered with ``shlex.join`` so the remote shell receives the
    exact argv the user typed locally, without needing manual quoting. With
    ``shell=True`` the arguments are joined verbatim and interpreted by the
    remote shell (enables ``~``, ``$VAR``, pipes, redirections).
    """
    cpath = control_path or default_control_path()
    cmd: list[str] = ["ssh"]
    for opt in SSH_OPTIONS:
        cmd.append(opt.format(control_path=cpath))
    if tty:
        cmd.append("-t")
    cmd.append(host)
    if command:
        if shell:
            cmd.append(" ".join(str(part) for part in command))
        else:
            cmd.append(shlex.join(str(part) for part in command))
    return cmd


def run_capture(
    host: str,
    command: Sequence[str],
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> subprocess.CompletedProcess:
    """Run a remote command over ssh and capture stdout/stderr as text."""
    return runner(
        build_ssh_command(host, command), capture_output=True, text=True
    )


def run_remote(
    host: str,
    command: Sequence[str] | None = None,
    tty: bool = False,
    shell: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> int:
    """Run the command over ssh with inherited stdio; return the ssh exit code."""
    result = runner(build_ssh_command(host, command, tty=tty, shell=shell))
    return int(result.returncode)
