"""Push/pull files and directories with rsync over the same ssh channel."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable, Sequence


def _rsync_cmd(
    src: str, dst: str, excludes: Sequence[str] = (), extra: Sequence[str] = ()
) -> list[str]:
    cmd = ["rsync", "-avz", "--partial"]
    for pat in excludes:
        cmd.extend(["--exclude", str(pat)])
    cmd.extend(str(x) for x in extra)
    cmd.extend([src, dst])
    return cmd


def build_push_command(
    host: str,
    local: str,
    remote: str,
    excludes: Sequence[str] = (),
) -> list[str]:
    local_path = os.path.expanduser(local)
    return _rsync_cmd(local_path, f"{host}:{remote}", excludes)


def build_pull_command(
    host: str,
    remote: str,
    local: str,
    excludes: Sequence[str] = (),
) -> list[str]:
    local_path = os.path.expanduser(local)
    return _rsync_cmd(f"{host}:{remote}", local_path, excludes)


def push(
    host: str,
    local: str,
    remote: str,
    excludes: Sequence[str] = (),
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> subprocess.CompletedProcess:
    local_path = os.path.expanduser(local)
    if not Path(local_path).exists():
        raise FileNotFoundError(f"local path not found: {local_path}")
    return runner(build_push_command(host, local, remote, excludes))


def pull(
    host: str,
    remote: str,
    local: str,
    excludes: Sequence[str] = (),
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> subprocess.CompletedProcess:
    local_path = os.path.expanduser(local)
    parent = os.path.dirname(os.path.abspath(local_path))
    os.makedirs(parent, exist_ok=True)
    return runner(build_pull_command(host, remote, local, excludes))
